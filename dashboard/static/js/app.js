/**
 * PROJECT POSEIDON - Dashboard Application
 * ==========================================
 * Real-time tactical display with WebSocket updates.
 * Renders tactical map, contacts, decisions, and system status.
 */

class PoseidonDashboard {
    constructor() {
        this.ws = null;
        this.state = {
            submarine: {},
            contacts: [],
            threats: [],
            decisions: [],
            events: [],
            communications: {},
            sensor_data: {},
            simulation: {},
            ai_status: {},
            mission_time: 0,
        };
        this.canvas = null;
        this.ctx = null;
        this.mapScale = 1.0; // pixels per km
        this.mapCenter = { x: 100, y: 100 }; // km
        this.animationFrame = null;

        this.init();
    }

    init() {
        this.canvas = document.getElementById('tacticalCanvas');
        if (this.canvas) {
            this.ctx = this.canvas.getContext('2d');
            this.resizeCanvas();
            window.addEventListener('resize', () => this.resizeCanvas());
        }

        this.connectWebSocket();
        this.startRenderLoop();
        this.startDemoMode();
    }

    // --- WebSocket ---
    connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws`;

        try {
            this.ws = new WebSocket(wsUrl);

            this.ws.onopen = () => {
                this.updateConnectionStatus(true);
                this.addEvent('info', 'Dashboard connected to POSEIDON core');
            };

            this.ws.onmessage = (event) => {
                const msg = JSON.parse(event.data);
                this.handleMessage(msg);
            };

            this.ws.onclose = () => {
                this.updateConnectionStatus(false);
                setTimeout(() => this.connectWebSocket(), 3000);
            };

            this.ws.onerror = () => {
                this.updateConnectionStatus(false);
            };
        } catch (e) {
            this.updateConnectionStatus(false);
        }
    }

    handleMessage(msg) {
        switch (msg.type) {
            case 'full_state':
                this.state = { ...this.state, ...msg.data };
                this.updateAllPanels();
                break;
            case 'submarine_update':
                this.state.submarine = msg.data;
                this.updateSubmarinePanel();
                break;
            case 'contacts_update':
                this.state.contacts = msg.data;
                this.updateContactsPanel();
                break;
            case 'threats_update':
                this.state.threats = msg.data;
                break;
            case 'decision':
                this.state.decisions.unshift(msg.data);
                if (this.state.decisions.length > 50) this.state.decisions.pop();
                this.updateDecisionsPanel();
                break;
            case 'event':
                this.state.events.unshift(msg.data);
                if (this.state.events.length > 100) this.state.events.pop();
                this.updateEventsPanel();
                break;
            case 'comms_update':
                this.state.communications = msg.data;
                this.updateCommsPanel();
                break;
            case 'sensor_update':
                this.state.sensor_data = msg.data;
                break;
            case 'simulation_update':
                this.state.simulation = msg.data;
                this.state.mission_time = msg.data.time || 0;
                this.updateHeaderStats();
                break;
            case 'ai_status':
                this.state.ai_status = msg.data;
                this.updateAIStatus();
                break;
        }
    }

    // --- Demo Mode (when no WebSocket) ---
    startDemoMode() {
        // Populate with demo data for summit presentation
        this.state.submarine = {
            lat: 35.5, lon: -72.3, depth: 180, speed: 6.5,
            heading: 045, battery: 78, noise_db: 85,
            state: 'PATROL', weapons: { torpedoes: 12, countermeasures: 8 }
        };

        this.state.contacts = [
            { id: 'S-001', type: 'submarine', name: 'GOBLIN', bearing: 045,
              range_km: 18.5, snr: 12.3, threat: 'HIGH', confidence: 0.82,
              depth: 220, speed: 5, heading: 210 },
            { id: 'W-003', type: 'warship', name: 'SIERRA-7', bearing: 120,
              range_km: 35.2, snr: 28.1, threat: 'MEDIUM', confidence: 0.91,
              depth: 0, speed: 18, heading: 280 },
            { id: 'M-012', type: 'merchant', name: 'CARGO-12', bearing: 270,
              range_km: 42.0, snr: 35.5, threat: 'NONE', confidence: 0.96,
              depth: 0, speed: 12, heading: 090 },
            { id: 'B-002', type: 'whale', name: 'BIO-CONTACT', bearing: 190,
              range_km: 8.3, snr: 15.8, threat: 'NONE', confidence: 0.73,
              depth: 45, speed: 3, heading: 170 },
        ];

        this.state.decisions = [
            { level: 'tactical', action: 'REDUCE SPEED TO 4 KTS',
              reasoning: 'Enemy submarine S-001 detected at 18.5km on closing bearing. Reducing acoustic signature to maintain tactical advantage.',
              confidence: 0.88, time: 'T+00:42:15', roe_check: 'PASSED' },
            { level: 'strategic', action: 'ALTER PATROL ROUTE',
              reasoning: 'Surface warship SIERRA-7 operating ASW pattern. Diverting south to maintain safe distance while preserving mission coverage.',
              confidence: 0.92, time: 'T+00:38:00', roe_check: 'PASSED' },
            { level: 'operational', action: 'DESCEND TO THERMAL LAYER',
              reasoning: 'Thermocline detected at 200m depth. Descending below layer to exploit acoustic shadow for improved concealment.',
              confidence: 0.95, time: 'T+00:35:30', roe_check: 'N/A' },
        ];

        this.state.events = [
            { time: 'T+00:42:15', type: 'warning', text: 'New submarine contact: GOBLIN bearing 045, range 18.5km' },
            { time: 'T+00:40:00', type: 'info', text: 'Burst transmission completed: 48 bytes, detection risk 12%' },
            { time: 'T+00:38:00', type: 'info', text: 'Patrol route updated: avoiding ASW zone' },
            { time: 'T+00:35:30', type: 'info', text: 'Depth change: 180m -> 210m (below thermocline)' },
            { time: 'T+00:30:00', type: 'info', text: 'Contact classified: SIERRA-7 (Arleigh Burke-class)' },
            { time: 'T+00:25:00', type: 'info', text: 'Mission checkpoint ALPHA reached' },
        ];

        this.state.communications = {
            mode: 'BURST', queued: 2, sent: 5, detection_risk: 0.12,
            last_tx: 'T+00:40:00', bandwidth: '1200 bps',
        };

        this.state.ai_status = {
            mode: 'TACTICAL', roe_level: 'HEIGHTENED',
            confidence: 0.88, decisions_made: 47,
        };

        this.updateAllPanels();
    }

    // --- Panel Updates ---
    updateAllPanels() {
        this.updateSubmarinePanel();
        this.updateContactsPanel();
        this.updateDecisionsPanel();
        this.updateEventsPanel();
        this.updateCommsPanel();
        this.updateHeaderStats();
        this.updateAIStatus();
    }

    updateSubmarinePanel() {
        const sub = this.state.submarine;
        const el = document.getElementById('subStats');
        if (!el) return;

        el.innerHTML = `
            <div class="sub-stat">
                <div class="label">Depth</div>
                <div class="value">${sub.depth || 0}<span class="unit">m</span></div>
            </div>
            <div class="sub-stat">
                <div class="label">Speed</div>
                <div class="value">${(sub.speed || 0).toFixed(1)}<span class="unit">kts</span></div>
            </div>
            <div class="sub-stat">
                <div class="label">Heading</div>
                <div class="value">${String(Math.round(sub.heading || 0)).padStart(3, '0')}<span class="unit">°</span></div>
            </div>
            <div class="sub-stat">
                <div class="label">Battery</div>
                <div class="value">${sub.battery || 0}<span class="unit">%</span></div>
            </div>
            <div class="sub-stat">
                <div class="label">Noise</div>
                <div class="value">${sub.noise_db || 0}<span class="unit">dB</span></div>
            </div>
            <div class="sub-stat">
                <div class="label">State</div>
                <div class="value" style="font-size:12px">${sub.state || 'INIT'}</div>
            </div>
        `;
    }

    updateContactsPanel() {
        const el = document.getElementById('contactsList');
        if (!el) return;

        const typeIcons = {
            submarine: 'S', warship: 'W', merchant: 'M',
            whale: 'B', torpedo: 'T', fishing: 'F', noise: 'N',
        };

        el.innerHTML = this.state.contacts.map(c => `
            <div class="contact-item">
                <div class="contact-icon ${c.type || 'unknown'}">
                    ${typeIcons[c.type] || '?'}
                </div>
                <div class="contact-info">
                    <div class="contact-name">${c.name || c.id}</div>
                    <div class="contact-detail">
                        BRG ${String(Math.round(c.bearing || 0)).padStart(3, '0')}° | 
                        ${(c.range_km || 0).toFixed(1)}km | 
                        SNR ${(c.snr || 0).toFixed(1)}dB
                    </div>
                </div>
                <div class="contact-threat threat-${(c.threat || 'none').toLowerCase()}">
                    ${c.threat || 'UNK'}
                </div>
            </div>
        `).join('');
    }

    updateDecisionsPanel() {
        const el = document.getElementById('decisionsList');
        if (!el) return;

        el.innerHTML = this.state.decisions.slice(0, 10).map(d => {
            const conf = d.confidence || 0;
            const confColor = conf > 0.8 ? 'var(--accent-green)' :
                              conf > 0.6 ? 'var(--accent-yellow)' : 'var(--accent-red)';
            return `
                <div class="decision-item ${d.level || ''}">
                    <div class="decision-header">
                        <span class="decision-type">${d.level || 'tactical'}</span>
                        <span class="decision-time">${d.time || ''}</span>
                    </div>
                    <div class="decision-action">${d.action || ''}</div>
                    <div class="decision-reasoning">${d.reasoning || ''}</div>
                    <div class="decision-confidence">
                        <div class="confidence-bar">
                            <div class="confidence-fill" style="width:${conf*100}%;background:${confColor}"></div>
                        </div>
                        <span class="confidence-label">${(conf*100).toFixed(0)}%</span>
                    </div>
                </div>
            `;
        }).join('');
    }

    updateEventsPanel() {
        const el = document.getElementById('eventLog');
        if (!el) return;

        const icons = { info: '●', warning: '▲', critical: '◆' };

        el.innerHTML = this.state.events.slice(0, 20).map(e => `
            <div class="event-item">
                <span class="event-time">${e.time || ''}</span>
                <span class="event-icon">${icons[e.type] || '●'}</span>
                <span class="event-text ${e.type || 'info'}">${e.text || ''}</span>
            </div>
        `).join('');
    }

    updateCommsPanel() {
        const comms = this.state.communications;
        const el = document.getElementById('commsStatus');
        if (!el || !comms) return;

        const modeClass = (comms.mode || '').toLowerCase() === 'silent' ? 'comms-silent' :
                          (comms.mode || '').toLowerCase() === 'burst' ? 'comms-burst' : 'comms-normal';

        el.innerHTML = `
            <div class="comms-row">
                <span class="label">Mode</span>
                <span class="comms-mode ${modeClass}">${comms.mode || 'SILENT'}</span>
            </div>
            <div class="comms-row">
                <span class="label">Queued</span>
                <span class="value">${comms.queued || 0} msgs</span>
            </div>
            <div class="comms-row">
                <span class="label">Sent</span>
                <span class="value">${comms.sent || 0} msgs</span>
            </div>
            <div class="comms-row">
                <span class="label">Detection Risk</span>
                <span class="value">${((comms.detection_risk || 0) * 100).toFixed(0)}%</span>
            </div>
            <div class="comms-row">
                <span class="label">Last TX</span>
                <span class="value">${comms.last_tx || 'N/A'}</span>
            </div>
            <div class="comms-row">
                <span class="label">Bandwidth</span>
                <span class="value">${comms.bandwidth || '1200 bps'}</span>
            </div>
        `;
    }

    updateHeaderStats() {
        const missionTime = document.getElementById('missionTime');
        const simSpeed = document.getElementById('simSpeed');
        if (missionTime) {
            const t = this.state.mission_time || 0;
            const h = Math.floor(t / 3600);
            const m = Math.floor((t % 3600) / 60);
            const s = Math.floor(t % 60);
            missionTime.textContent = `T+${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;
        }
        if (simSpeed) {
            simSpeed.textContent = `${(this.state.simulation.speed_multiplier || 1)}x`;
        }
    }

    updateAIStatus() {
        const ai = this.state.ai_status;
        const roeBadge = document.getElementById('roeBadge');
        if (roeBadge && ai.roe_level) {
            const roeClass = {
                'PEACETIME': 'roe-peacetime', 'HEIGHTENED': 'roe-heightened',
                'WARTIME_DEFENSIVE': 'roe-defensive', 'WARTIME_OFFENSIVE': 'roe-offensive',
            }[ai.roe_level] || 'roe-peacetime';
            roeBadge.className = `roe-badge ${roeClass}`;
            roeBadge.textContent = `ROE: ${ai.roe_level}`;
        }

        const aiMode = document.getElementById('aiMode');
        if (aiMode && ai.mode) {
            aiMode.textContent = ai.mode;
        }
    }

    updateConnectionStatus(connected) {
        const dot = document.getElementById('statusDot');
        const text = document.getElementById('statusText');
        if (dot) {
            dot.style.background = connected ? 'var(--accent-green)' : 'var(--accent-red)';
        }
        if (text) {
            text.textContent = connected ? 'CONNECTED' : 'RECONNECTING...';
        }
    }

    addEvent(type, text) {
        const t = this.state.mission_time || 0;
        const h = Math.floor(t / 3600);
        const m = Math.floor((t % 3600) / 60);
        const s = Math.floor(t % 60);
        const timeStr = `T+${String(h).padStart(2,'0')}:${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;

        this.state.events.unshift({ time: timeStr, type, text });
        this.updateEventsPanel();
    }

    // --- Tactical Map Rendering ---
    resizeCanvas() {
        if (!this.canvas) return;
        const rect = this.canvas.parentElement.getBoundingClientRect();
        this.canvas.width = rect.width * window.devicePixelRatio;
        this.canvas.height = rect.height * window.devicePixelRatio;
        this.canvas.style.width = rect.width + 'px';
        this.canvas.style.height = rect.height + 'px';
        this.ctx.scale(window.devicePixelRatio, window.devicePixelRatio);
        this.mapScale = Math.min(rect.width, rect.height) / 100; // 100km view
    }

    startRenderLoop() {
        const render = () => {
            this.renderTacticalMap();
            this.animationFrame = requestAnimationFrame(render);
        };
        render();
    }

    renderTacticalMap() {
        if (!this.ctx || !this.canvas) return;
        const ctx = this.ctx;
        const w = this.canvas.width / window.devicePixelRatio;
        const h = this.canvas.height / window.devicePixelRatio;

        // Clear
        ctx.fillStyle = '#0a0e17';
        ctx.fillRect(0, 0, w, h);

        // Grid
        this.drawGrid(ctx, w, h);

        // Range rings
        this.drawRangeRings(ctx, w, h);

        // Draw contacts
        this.drawContacts(ctx, w, h);

        // Draw own submarine
        this.drawSubmarine(ctx, w, h);

        // Draw compass
        this.drawCompass(ctx, w, h);
    }

    drawGrid(ctx, w, h) {
        ctx.strokeStyle = 'rgba(42, 58, 74, 0.3)';
        ctx.lineWidth = 0.5;
        const spacing = this.mapScale * 10; // 10km grid

        for (let x = spacing; x < w; x += spacing) {
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, h);
            ctx.stroke();
        }
        for (let y = spacing; y < h; y += spacing) {
            ctx.beginPath();
            ctx.moveTo(0, y);
            ctx.lineTo(w, y);
            ctx.stroke();
        }
    }

    drawRangeRings(ctx, w, h) {
        const cx = w / 2;
        const cy = h / 2;

        ctx.strokeStyle = 'rgba(34, 211, 238, 0.15)';
        ctx.lineWidth = 0.5;
        ctx.setLineDash([4, 4]);

        const ranges = [10, 20, 30, 50]; // km
        ranges.forEach(r => {
            const px = r * this.mapScale;
            ctx.beginPath();
            ctx.arc(cx, cy, px, 0, Math.PI * 2);
            ctx.stroke();

            // Label
            ctx.fillStyle = 'rgba(34, 211, 238, 0.3)';
            ctx.font = '9px JetBrains Mono, monospace';
            ctx.fillText(`${r}km`, cx + px + 3, cy - 3);
        });

        ctx.setLineDash([]);
    }

    drawSubmarine(ctx, w, h) {
        const cx = w / 2;
        const cy = h / 2;
        const sub = this.state.submarine;
        const heading = (sub.heading || 0) * Math.PI / 180;

        // Submarine icon
        ctx.save();
        ctx.translate(cx, cy);
        ctx.rotate(heading - Math.PI / 2);

        // Hull
        ctx.fillStyle = 'rgba(34, 211, 238, 0.8)';
        ctx.beginPath();
        ctx.moveTo(0, -12);
        ctx.lineTo(-6, 8);
        ctx.lineTo(0, 5);
        ctx.lineTo(6, 8);
        ctx.closePath();
        ctx.fill();

        // Heading line
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.4)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, -12);
        ctx.lineTo(0, -40);
        ctx.stroke();

        ctx.restore();

        // Noise circle (represents acoustic signature)
        const noiseRadius = (sub.noise_db || 85) / 150 * 30;
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.1)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(cx, cy, noiseRadius, 0, Math.PI * 2);
        ctx.stroke();
    }

    drawContacts(ctx, w, h) {
        const cx = w / 2;
        const cy = h / 2;

        const colors = {
            submarine: '#ef4444', warship: '#f97316', merchant: '#64748b',
            whale: '#22d3ee', torpedo: '#ef4444', fishing: '#94a3b8',
        };

        const icons = {
            submarine: '◆', warship: '■', merchant: '●',
            whale: '~', torpedo: '▸', fishing: '●',
        };

        this.state.contacts.forEach(c => {
            const bearing = (c.bearing || 0) * Math.PI / 180;
            const range = (c.range_km || 0) * this.mapScale;

            const x = cx + Math.sin(bearing) * range;
            const y = cy - Math.cos(bearing) * range;

            const color = colors[c.type] || '#8b5cf6';

            // Contact dot
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(x, y, 5, 0, Math.PI * 2);
            ctx.fill();

            // Heading vector
            if (c.heading !== undefined) {
                const ch = c.heading * Math.PI / 180;
                ctx.strokeStyle = color;
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.moveTo(x, y);
                ctx.lineTo(x + Math.sin(ch) * 15, y - Math.cos(ch) * 15);
                ctx.stroke();
            }

            // Label
            ctx.fillStyle = color;
            ctx.font = '10px JetBrains Mono, monospace';
            ctx.fillText(c.name || c.id, x + 8, y - 8);

            // Threat ring
            if (c.threat === 'HIGH' || c.threat === 'CRITICAL') {
                ctx.strokeStyle = color;
                ctx.lineWidth = 1;
                ctx.globalAlpha = 0.3 + 0.2 * Math.sin(Date.now() / 500);
                ctx.beginPath();
                ctx.arc(x, y, 10, 0, Math.PI * 2);
                ctx.stroke();
                ctx.globalAlpha = 1;
            }
        });
    }

    drawCompass(ctx, w, h) {
        const cx = w - 50;
        const cy = 60;
        const r = 30;

        ctx.strokeStyle = 'rgba(148, 163, 184, 0.3)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.stroke();

        const dirs = [
            { label: 'N', angle: 0 }, { label: 'E', angle: 90 },
            { label: 'S', angle: 180 }, { label: 'W', angle: 270 },
        ];

        ctx.fillStyle = 'rgba(148, 163, 184, 0.5)';
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';

        dirs.forEach(d => {
            const a = d.angle * Math.PI / 180 - Math.PI / 2;
            ctx.fillText(d.label, cx + Math.cos(a) * (r + 10), cy + Math.sin(a) * (r + 10));

            // Tick
            ctx.beginPath();
            ctx.moveTo(cx + Math.cos(a) * (r - 3), cy + Math.sin(a) * (r - 3));
            ctx.lineTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r);
            ctx.stroke();
        });

        // Own heading indicator
        const subHeading = ((this.state.submarine.heading || 0) - 90) * Math.PI / 180;
        ctx.fillStyle = 'var(--accent-cyan, #22d3ee)';
        ctx.beginPath();
        ctx.moveTo(
            cx + Math.cos(subHeading) * (r - 8),
            cy + Math.sin(subHeading) * (r - 8)
        );
        ctx.lineTo(
            cx + Math.cos(subHeading - 0.15) * (r + 2),
            cy + Math.sin(subHeading - 0.15) * (r + 2)
        );
        ctx.lineTo(
            cx + Math.cos(subHeading + 0.15) * (r + 2),
            cy + Math.sin(subHeading + 0.15) * (r + 2)
        );
        ctx.closePath();
        ctx.fill();

        ctx.textAlign = 'start';
        ctx.textBaseline = 'alphabetic';
    }
}

// Initialize on load
document.addEventListener('DOMContentLoaded', () => {
    window.poseidon = new PoseidonDashboard();
});
