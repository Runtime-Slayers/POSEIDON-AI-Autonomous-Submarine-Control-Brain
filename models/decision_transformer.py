"""
PROJECT POSEIDON - Decision Transformer Model
===============================================
State-of-the-art sequence model for tactical decision-making.

Architecture:
  - GPT-style transformer operating on (Return, State, Action) triples
  - Causal self-attention over trajectory history
  - Conditioned on desired return → generates optimal actions
  - Handles multi-modal inputs (continuous state + categorical actions)

Key Innovation:
  Decision Transformer reframes RL as sequence prediction.
  Instead of learning a value function, it learns to generate
  actions that achieve a desired cumulative reward.

  Input:  [R̂₁, s₁, a₁, R̂₂, s₂, a₂, ..., R̂ₜ, sₜ]
  Output: aₜ (predicted optimal action)

  Where R̂ₜ = desired return-to-go from timestep t.

This enables:
  - Offline learning from expert demonstrations
  - No need for environment interaction during training
  - Conditional generation (specify desired performance level)
  - Handles long-horizon credit assignment naturally

Model Scale:
  - Parameters: ~8M (deployable on submarine compute)
  - Context: 20 timesteps
  - Inference: <5ms per decision
"""

import math
import os
import json
import numpy as np
from typing import Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch not available. Decision Transformer requires PyTorch.")


if TORCH_AVAILABLE:
    
    # ═══════════════════════════════════════════════════════════════════
    # CORE TRANSFORMER COMPONENTS
    # ═══════════════════════════════════════════════════════════════════
    
    class CausalSelfAttention(nn.Module):
        """Multi-head causal (masked) self-attention."""
        
        def __init__(self, n_embd: int, n_head: int, block_size: int,
                     dropout: float = 0.1):
            super().__init__()
            assert n_embd % n_head == 0
            self.n_head = n_head
            self.n_embd = n_embd
            self.head_dim = n_embd // n_head
            
            self.key = nn.Linear(n_embd, n_embd)
            self.query = nn.Linear(n_embd, n_embd)
            self.value = nn.Linear(n_embd, n_embd)
            self.proj = nn.Linear(n_embd, n_embd)
            
            self.attn_drop = nn.Dropout(dropout)
            self.resid_drop = nn.Dropout(dropout)
            
            # Causal mask
            self.register_buffer("mask",
                torch.tril(torch.ones(block_size, block_size))
                     .view(1, 1, block_size, block_size))
        
        def forward(self, x):
            B, T, C = x.size()
            
            k = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            v = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            
            # Scaled dot-product attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_drop(att)
            
            y = att @ v
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            y = self.resid_drop(self.proj(y))
            return y
    
    
    class TransformerBlock(nn.Module):
        """Transformer block with pre-norm architecture."""
        
        def __init__(self, n_embd: int, n_head: int, block_size: int,
                     dropout: float = 0.1):
            super().__init__()
            self.ln1 = nn.LayerNorm(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)
            self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
            self.mlp = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.GELU(),
                nn.Linear(4 * n_embd, n_embd),
                nn.Dropout(dropout),
            )
        
        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x
    
    
    # ═══════════════════════════════════════════════════════════════════
    # DECISION TRANSFORMER
    # ═══════════════════════════════════════════════════════════════════
    
    class DecisionTransformer(nn.Module):
        """
        Decision Transformer for submarine tactical decisions.
        
        Takes a trajectory of (return-to-go, state, action) tokens
        and predicts the next action.
        
        Architecture:
          - State encoder: 128 → n_embd
          - Action encoder: 32 → n_embd
          - Return encoder: 1 → n_embd
          - Timestep embedding
          - N transformer blocks
          - Action prediction head
        """
        
        def __init__(self,
                     state_dim: int = 128,
                     action_dim: int = 32,
                     n_embd: int = 256,
                     n_head: int = 8,
                     n_layer: int = 6,
                     context_len: int = 20,
                     max_timestep: int = 1000,
                     dropout: float = 0.1):
            super().__init__()
            
            self.state_dim = state_dim
            self.action_dim = action_dim
            self.n_embd = n_embd
            self.context_len = context_len
            
            # Each timestep has 3 tokens: return, state, action
            block_size = 3 * context_len
            
            # Token embedders
            self.state_encoder = nn.Sequential(
                nn.Linear(state_dim, n_embd),
                nn.LayerNorm(n_embd),
                nn.GELU(),
                nn.Linear(n_embd, n_embd),
            )
            
            self.action_encoder = nn.Sequential(
                nn.Linear(action_dim, n_embd),
                nn.LayerNorm(n_embd),
                nn.GELU(),
                nn.Linear(n_embd, n_embd),
            )
            
            self.return_encoder = nn.Sequential(
                nn.Linear(1, n_embd),
                nn.LayerNorm(n_embd),
                nn.GELU(),
                nn.Linear(n_embd, n_embd),
            )
            
            # Positional + timestep embeddings
            self.pos_embd = nn.Parameter(
                torch.zeros(1, block_size, n_embd))
            self.timestep_embd = nn.Embedding(max_timestep, n_embd)
            
            # Token type embeddings (return=0, state=1, action=2)
            self.token_type_embd = nn.Embedding(3, n_embd)
            
            # Transformer
            self.drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList([
                TransformerBlock(n_embd, n_head, block_size, dropout)
                for _ in range(n_layer)
            ])
            self.ln_f = nn.LayerNorm(n_embd)
            
            # Prediction heads
            self.action_head = nn.Sequential(
                nn.Linear(n_embd, n_embd),
                nn.GELU(),
                nn.Linear(n_embd, action_dim),
            )
            
            # For return prediction (auxiliary task)
            self.return_head = nn.Sequential(
                nn.Linear(n_embd, n_embd // 2),
                nn.GELU(),
                nn.Linear(n_embd // 2, 1),
            )
            
            # State prediction (auxiliary task for representation learning)
            self.state_head = nn.Sequential(
                nn.Linear(n_embd, n_embd),
                nn.GELU(),
                nn.Linear(n_embd, state_dim),
            )
            
            # Initialize weights
            self.apply(self._init_weights)
            
            # Count parameters
            n_params = sum(p.numel() for p in self.parameters())
            print(f"[DT] Decision Transformer: {n_params:,} parameters")
        
        def _init_weights(self, module):
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        
        def forward(self,
                    states: torch.Tensor,      # (B, T, state_dim)
                    actions: torch.Tensor,     # (B, T, action_dim)
                    returns_to_go: torch.Tensor,# (B, T, 1)
                    timesteps: torch.Tensor,   # (B, T)
                    attention_mask: torch.Tensor = None):
            """
            Forward pass.
            Returns dict with action_preds (primary) + auxiliary predictions.
            """
            B, T, _ = states.shape
            
            # Encode each modality
            state_embds = self.state_encoder(states)      # (B, T, n_embd)
            action_embds = self.action_encoder(actions)    # (B, T, n_embd)
            return_embds = self.return_encoder(returns_to_go) # (B, T, n_embd)
            
            # Add timestep embeddings
            time_embds = self.timestep_embd(
                timesteps.clamp(0, 999).long())  # (B, T, n_embd)
            
            state_embds = state_embds + time_embds
            action_embds = action_embds + time_embds
            return_embds = return_embds + time_embds
            
            # Add token type embeddings
            token_types = torch.tensor([0, 1, 2], device=states.device)
            type_embds = self.token_type_embd(token_types)  # (3, n_embd)
            
            return_embds = return_embds + type_embds[0]
            state_embds = state_embds + type_embds[1]
            action_embds = action_embds + type_embds[2]
            
            # Interleave: [r1, s1, a1, r2, s2, a2, ...]
            # Shape: (B, 3*T, n_embd)
            stacked = torch.stack(
                [return_embds, state_embds, action_embds], dim=2
            ).reshape(B, 3 * T, self.n_embd)
            
            # Add positional embedding
            pos = self.pos_embd[:, :3 * T, :]
            stacked = self.drop(stacked + pos)
            
            # Apply transformer
            for block in self.blocks:
                stacked = block(stacked)
            stacked = self.ln_f(stacked)
            
            # Extract state positions (indices 1, 4, 7, ... = 3k+1)
            # Action predictions come from state tokens
            state_outputs = stacked[:, 1::3, :]  # (B, T, n_embd)
            
            # Extract return positions for state prediction
            return_outputs = stacked[:, 0::3, :]  # (B, T, n_embd)
            
            # Extract action positions for return prediction
            action_outputs = stacked[:, 2::3, :]  # (B, T, n_embd)
            
            # Predict
            action_preds = self.action_head(state_outputs)    # (B, T, action_dim)
            return_preds = self.return_head(action_outputs)   # (B, T, 1)
            state_preds = self.state_head(return_outputs)     # (B, T, state_dim)
            
            return {
                "action_preds": action_preds,
                "return_preds": return_preds,
                "state_preds": state_preds,
            }
        
        @torch.no_grad()
        def predict_action(self,
                           states: torch.Tensor,
                           actions: torch.Tensor,
                           returns_to_go: torch.Tensor,
                           timesteps: torch.Tensor) -> torch.Tensor:
            """
            Predict next action given trajectory so far.
            Used at inference time.
            
            Returns action vector (action_dim,).
            """
            self.eval()
            
            # Ensure batch dim
            if states.dim() == 2:
                states = states.unsqueeze(0)
                actions = actions.unsqueeze(0)
                returns_to_go = returns_to_go.unsqueeze(0)
                timesteps = timesteps.unsqueeze(0)
            
            # Truncate to context length
            T = min(states.shape[1], self.context_len)
            states = states[:, -T:]
            actions = actions[:, -T:]
            returns_to_go = returns_to_go[:, -T:]
            timesteps = timesteps[:, -T:]
            
            outputs = self.forward(states, actions, returns_to_go, timesteps)
            
            # Take last timestep's action prediction
            return outputs["action_preds"][:, -1, :]
    
    
    # ═══════════════════════════════════════════════════════════════════
    # TACTICAL DECISION DECODER
    # ═══════════════════════════════════════════════════════════════════
    
    class TacticalDecoder:
        """
        Decodes raw action vectors from the Decision Transformer
        into concrete tactical decisions.
        """
        
        ACTION_NAMES = [
            "maintain_course", "alter_course", "reverse_course",
            "go_deep", "go_shallow", "hover", "bottom_sit",
            "sprint_away", "creep_away", "reduce_speed",
            "increase_speed", "go_silent", "enter_thermocline",
            "exit_thermocline", "use_bottom_masking", "emcon_alpha",
            "deploy_countermeasures", "deploy_decoy",
            "activate_active_sonar", "launch_torpedo"
        ]
        
        def decode(self, action_vec: np.ndarray) -> Dict:
            """
            Decode 32-dim action vector into tactical decision.
            """
            # First 20 dims: action probabilities
            action_probs = action_vec[:20]
            action_idx = int(np.argmax(action_probs))
            action_conf = float(np.max(action_probs))
            
            # Normalize confidence
            total = np.sum(np.exp(action_probs))
            if total > 0:
                action_conf = float(np.exp(action_probs[action_idx]) / total)
            
            # Last 12 dims: continuous parameters
            params = action_vec[20:]
            target_speed = float(params[0] * 20.0)      # denormalize
            target_depth = float(params[1] * 2500.0)
            target_heading = float(params[2] * 360.0)
            confidence = float(np.clip(params[3], 0, 1))
            urgency = float(np.clip(params[4], 0, 1))
            stealth_priority = float(np.clip(params[5], 0, 1))
            
            action_name = (self.ACTION_NAMES[action_idx] 
                          if action_idx < len(self.ACTION_NAMES) 
                          else "maintain_course")
            
            return {
                "action": action_name,
                "action_idx": action_idx,
                "action_confidence": round(action_conf, 3),
                "target_speed_kt": round(max(0, min(20, target_speed)), 1),
                "target_depth_m": round(max(10, min(2500, target_depth)), 0),
                "target_heading_deg": round(target_heading % 360, 1),
                "confidence": round(confidence, 3),
                "urgency": round(urgency, 3),
                "stealth_priority": round(stealth_priority, 3),
                "top3_actions": [
                    self.ACTION_NAMES[i] for i in np.argsort(action_probs)[-3:][::-1]
                    if i < len(self.ACTION_NAMES)
                ],
            }
    
    
    # ═══════════════════════════════════════════════════════════════════
    # INFERENCE ENGINE (runs on submarine)
    # ═══════════════════════════════════════════════════════════════════
    
    class DecisionEngine:
        """
        Real-time decision engine wrapping the Decision Transformer.
        Maintains trajectory buffer and generates decisions.
        """
        
        def __init__(self, model_path: str = None,
                     context_len: int = 20,
                     desired_return: float = 1.0):
            self.context_len = context_len
            self.desired_return = desired_return
            self.decoder = TacticalDecoder()
            
            # Trajectory buffers
            self.states_buf = []
            self.actions_buf = []
            self.returns_buf = []
            self.timesteps_buf = []
            self.timestep = 0
            
            # Model
            self.model = DecisionTransformer(
                state_dim=128,
                action_dim=32,
                n_embd=256,
                n_head=8,
                n_layer=6,
                context_len=context_len,
            )
            
            # Try to load weights
            if model_path and os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location='cpu',
                                        weights_only=True)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"[DT] Loaded model from {model_path}")
            else:
                print("[DT] No weights loaded - using random initialization")
            
            self.model.eval()
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model = self.model.to(self.device)
        
        def decide(self, state_vec: np.ndarray) -> Dict:
            """
            Given current state vector (128-dim), predict optimal action.
            Maintains internal trajectory buffer.
            """
            # Add state
            self.states_buf.append(state_vec)
            self.timesteps_buf.append(self.timestep)
            self.timestep += 1
            
            # Compute return-to-go
            rtg = self.desired_return  # conditioned on achieving optimal return
            self.returns_buf.append(rtg)
            
            # Pad actions if needed
            if len(self.actions_buf) < len(self.states_buf):
                self.actions_buf.append(np.zeros(32, dtype=np.float32))
            
            # Prepare tensors
            T = min(len(self.states_buf), self.context_len)
            
            states = torch.FloatTensor(
                np.array(self.states_buf[-T:])
            ).unsqueeze(0).to(self.device)
            
            actions = torch.FloatTensor(
                np.array(self.actions_buf[-T:])
            ).unsqueeze(0).to(self.device)
            
            returns = torch.FloatTensor(
                np.array(self.returns_buf[-T:]).reshape(-1, 1)
            ).unsqueeze(0).to(self.device)
            
            timesteps = torch.LongTensor(
                np.array(self.timesteps_buf[-T:])
            ).unsqueeze(0).to(self.device)
            
            # Predict
            action_vec = self.model.predict_action(
                states, actions, returns, timesteps
            ).cpu().numpy().flatten()
            
            # Update action buffer
            self.actions_buf[-1] = action_vec
            
            # Keep buffer bounded
            max_buf = self.context_len * 2
            if len(self.states_buf) > max_buf:
                self.states_buf = self.states_buf[-self.context_len:]
                self.actions_buf = self.actions_buf[-self.context_len:]
                self.returns_buf = self.returns_buf[-self.context_len:]
                self.timesteps_buf = self.timesteps_buf[-self.context_len:]
            
            # Decode
            return self.decoder.decode(action_vec)
        
        def reset(self):
            self.states_buf = []
            self.actions_buf = []
            self.returns_buf = []
            self.timesteps_buf = []
            self.timestep = 0

else:
    # Fallback when PyTorch not available
    class DecisionTransformer:
        def __init__(self, **kwargs):
            print("[DT] PyTorch not available")
    
    class DecisionEngine:
        def __init__(self, **kwargs):
            print("[DT] PyTorch not available")
        def decide(self, state_vec):
            return {"action": "maintain_course", "confidence": 0.5}
        def reset(self):
            pass
    
    class TacticalDecoder:
        def decode(self, action_vec):
            return {"action": "maintain_course"}
