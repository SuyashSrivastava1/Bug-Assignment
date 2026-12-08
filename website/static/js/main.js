// website/static/js/main.js

let radarChart = null;

document.addEventListener('DOMContentLoaded', () => {
    initParticles();
    initTabs();
    initSuggestions();
    initStatusPolling();
    initCounters();
    
    // Bind form buttons
    document.getElementById('btn-assign-custom').addEventListener('click', handleCustomSubmit);
    document.getElementById('btn-assign-github').addEventListener('click', handleGithubSubmit);
});

// --- API Polling & State ---

function initStatusPolling() {
    const statusIndicator = document.getElementById('status-indicator');
    const customBtn = document.getElementById('btn-assign-custom');
    const githubBtn = document.getElementById('btn-assign-github');
    
    const checkStatus = async () => {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            
            if (data.ready) {
                statusIndicator.className = 'status-indicator ready';
                statusIndicator.innerHTML = '<i class="fas fa-check-circle"></i> Model Ready';
                customBtn.disabled = false;
                githubBtn.disabled = false;
            } else if (data.error) {
                statusIndicator.className = 'status-indicator error';
                statusIndicator.innerHTML = '<i class="fas fa-exclamation-triangle"></i> Load Error';
                statusIndicator.title = data.error;
            } else {
                // Still loading, check again
                setTimeout(checkStatus, 2000);
            }
        } catch (err) {
            console.error("Status check failed", err);
            setTimeout(checkStatus, 3000);
        }
    };
    
    checkStatus();
}

// --- Form Handling ---

async function handleCustomSubmit() {
    const desc = document.getElementById('bug-desc').value.trim();
    if (!desc) {
        alert("Please enter a bug description.");
        return;
    }
    
    const severity = document.querySelector('input[name="severity"]:checked').value;
    
    showLoading("Extracting NLP features and scoring via XGBoost...");
    
    try {
        const res = await fetch('/api/assign/custom', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ description: desc, severity: severity })
        });
        
        const data = await res.json();
        if (data.success) {
            renderResults(data);
        } else {
            showError(data.error);
        }
    } catch (err) {
        showError("Failed to connect to backend API.");
    }
}

async function handleGithubSubmit() {
    const url = document.getElementById('github-url').value.trim();
    if (!url) {
        alert("Please enter a GitHub issue URL.");
        return;
    }
    
    showLoading("Fetching GitHub history & building candidate pool (this takes 10-30s)...");
    
    try {
        const res = await fetch('/api/assign/github', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url: url })
        });
        
        const data = await res.json();
        if (data.success) {
            renderResults(data);
        } else {
            showError(data.error);
        }
    } catch (err) {
        showError("Failed to connect to backend API.");
    }
}

// --- UI Updates ---

function showLoading(msg) {
    document.getElementById('results-empty').classList.remove('active');
    document.getElementById('results-content').classList.remove('active');
    
    const loading = document.getElementById('results-loading');
    document.getElementById('loading-text').textContent = msg;
    loading.classList.add('active');
}

function showError(msg) {
    document.getElementById('results-loading').classList.remove('active');
    document.getElementById('results-content').classList.remove('active');
    
    const empty = document.getElementById('results-empty');
    empty.innerHTML = `<i class="fas fa-exclamation-triangle text-danger"></i><p>${msg}</p>`;
    empty.classList.add('active');
}

function renderResults(data) {
    document.getElementById('results-loading').classList.remove('active');
    document.getElementById('results-empty').classList.remove('active');
    
    // Winner
    document.getElementById('res-name').textContent = data.best_developer.name;
    document.getElementById('res-score').textContent = data.best_score.toFixed(4);
    document.getElementById('res-exp').textContent = data.best_developer.experience;
    document.getElementById('res-time').textContent = data.best_developer.fix_time + 'h';
    document.getElementById('res-latency').textContent = data.latency_ms + 'ms';
    
    // Rankings
    const rankingsList = document.getElementById('rankings-list');
    rankingsList.innerHTML = '';
    
    // Skip the first one (winner)
    data.rankings.slice(1, 6).forEach((rank, idx) => {
        const maxScore = data.best_score || 1;
        const pct = Math.max(5, (rank.score / maxScore) * 100);
        
        const div = document.createElement('div');
        div.className = 'ranking-item';
        div.innerHTML = `
            <span>#${idx + 2}</span>
            <div>
                <span class="ranking-name">${rank.developer.name}</span>
                <div class="ranking-bar-bg">
                    <div class="ranking-bar-fill" style="width: 0%"></div>
                </div>
            </div>
            <span class="ranking-score">${rank.score.toFixed(4)}</span>
        `;
        rankingsList.appendChild(div);
        
        // Animate bar
        setTimeout(() => {
            div.querySelector('.ranking-bar-fill').style.width = `${pct}%`;
        }, 100 + (idx * 150));
    });
    
    // Render Radar
    if (data.weights) {
        renderRadar(data.weights);
    }
    
    document.getElementById('results-content').classList.add('active');
}

function renderRadar(weights) {
    const ctx = document.getElementById('radar-chart').getContext('2d');
    
    const labels = Object.keys(weights);
    const dataVals = Object.values(weights);
    
    if (radarChart) radarChart.destroy();
    
    // Requires Chart.js included in HTML
    radarChart = new Chart(ctx, {
        type: 'radar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Semantic Weight',
                data: dataVals,
                backgroundColor: 'rgba(34, 211, 238, 0.2)',
                borderColor: 'rgba(34, 211, 238, 1)',
                pointBackgroundColor: 'rgba(99, 102, 241, 1)',
                borderWidth: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                r: {
                    angleLines: { color: 'rgba(255, 255, 255, 0.1)' },
                    grid: { color: 'rgba(255, 255, 255, 0.1)' },
                    pointLabels: { color: '#94a3b8', font: { size: 10 } },
                    ticks: { display: false }
                }
            },
            plugins: { legend: { display: false } }
        }
    });
}

// --- Interactions ---

function initTabs() {
    const btns = document.querySelectorAll('.tab-btn');
    btns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active from all
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            
            // Set active
            btn.classList.add('active');
            document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
        });
    });
    
    // Severity pills
    const pills = document.querySelectorAll('.severity-pill');
    pills.forEach(pill => {
        pill.addEventListener('click', () => {
            pills.forEach(p => p.classList.remove('active'));
            pill.classList.add('active');
            pill.querySelector('input').checked = true;
        });
    });
}

function initSuggestions() {
    const text = document.getElementById('bug-desc');
    document.querySelectorAll('.suggestion-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            text.value = btn.textContent;
            // Highlight a little flash
            text.style.backgroundColor = 'rgba(99,102,241,0.2)';
            setTimeout(() => text.style.backgroundColor = 'rgba(0,0,0,0.2)', 300);
        });
    });
}

// --- Visual Effects ---

function initCounters() {
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const counter = entry.target;
                const target = parseInt(counter.getAttribute('data-target'));
                animateValue(counter, 0, target, 2000);
                observer.unobserve(counter);
            }
        });
    });
    
    document.querySelectorAll('.counter-val').forEach(c => observer.observe(c));
}

function animateValue(obj, start, end, duration) {
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        obj.innerHTML = Math.floor(progress * (end - start) + start).toLocaleString();
        if (progress < 1) {
            window.requestAnimationFrame(step);
        }
    };
    window.requestAnimationFrame(step);
}

function initParticles() {
    const canvas = document.getElementById('particle-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    let width, height, particles;
    
    function resize() {
        width = canvas.width = window.innerWidth;
        height = canvas.height = window.innerHeight;
    }
    
    class Particle {
        constructor() {
            this.x = Math.random() * width;
            this.y = Math.random() * height;
            this.vx = (Math.random() - 0.5) * 0.5;
            this.vy = (Math.random() - 0.5) * 0.5;
            this.size = Math.random() * 2;
        }
        update() {
            this.x += this.vx;
            this.y += this.vy;
            if (this.x < 0 || this.x > width) this.vx = -this.vx;
            if (this.y < 0 || this.y > height) this.vy = -this.vy;
        }
        draw() {
            ctx.fillStyle = 'rgba(99, 102, 241, 0.3)';
            ctx.beginPath();
            ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
            ctx.fill();
        }
    }
    
    function init() {
        resize();
        particles = [];
        for (let i = 0; i < 50; i++) particles.push(new Particle());
        window.addEventListener('resize', resize);
        requestAnimationFrame(animate);
    }
    
    function animate() {
        ctx.clearRect(0, 0, width, height);
        particles.forEach(p => {
            p.update();
            p.draw();
        });
        
        // Draw lines between close particles
        ctx.strokeStyle = 'rgba(99, 102, 241, 0.1)';
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx*dx + dy*dy);
                if (dist < 150) {
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.stroke();
                }
            }
        }
        requestAnimationFrame(animate);
    }
    
    init();
}
