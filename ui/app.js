/**
 * RSEARCH-GNN-RAG: Dashboard Controller
 */

// ── Navbar scroll effect ──────────────────────────────────────────
window.addEventListener('scroll', () => {
    const navbar = document.getElementById('navbar');
    if (navbar) navbar.classList.toggle('scrolled', window.scrollY > 20);
});

// ── Floating particles ────────────────────────────────────────────
(function initParticles() {
    const canvas = document.getElementById('particle-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    function resize() {
        canvas.width  = canvas.offsetWidth;
        canvas.height = canvas.offsetHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    const COLORS = ['rgba(124,58,237,0.6)', 'rgba(37,99,235,0.5)', 'rgba(5,150,105,0.4)'];
    const particles = Array.from({ length: 50 }, () => ({
        x: Math.random() * canvas.width,
        y: Math.random() * canvas.height,
        r: Math.random() * 2 + 0.5,
        dx: (Math.random() - 0.5) * 0.4,
        dy: (Math.random() - 0.5) * 0.4,
        color: COLORS[Math.floor(Math.random() * COLORS.length)]
    }));

    function draw() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        particles.forEach(p => {
            p.x += p.dx; p.y += p.dy;
            if (p.x < 0 || p.x > canvas.width)  p.dx *= -1;
            if (p.y < 0 || p.y > canvas.height) p.dy *= -1;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
            ctx.fillStyle = p.color;
            ctx.fill();
        });
        // draw connection lines between close particles
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 120) {
                    ctx.beginPath();
                    ctx.strokeStyle = `rgba(124,58,237,${0.08 * (1 - dist / 120)})`;
                    ctx.lineWidth = 0.6;
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.stroke();
                }
            }
        }
        requestAnimationFrame(draw);
    }
    draw();
})();

document.addEventListener('DOMContentLoaded', () => {
    // UI Elements
    const searchInput = document.getElementById('search-input');
    const searchBtn = document.getElementById('search-btn');
    const newSearchBtn = document.getElementById('new-search-btn');
    const heroSection = document.getElementById('hero-section');
    const resultsContainer = document.getElementById('results-container');
    const papersContainer = document.getElementById('papers-container');
    const aiSummaryContent = document.getElementById('ai-summary-content');
    const headerQueryText = document.getElementById('header-query-text');
    const suggestedContainer = document.querySelector('.suggested-topics');

    // Default curated suggestions (Actual papers guaranteed to exist in our DB)
    const DEFAULT_SUGGESTIONS = [
        "Deep Residual Learning for Image Recognition",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "Chain of Thought Prompting Elicits Reasoning in Large Language Models",
        "LoRA: Low-Rank Adaptation of Large Language Models",
        "Training language models to follow instructions with human feedback",
        "Image-to-Image Translation with Conditional Adversarial Networks"
    ];

    let latestPapers = [];

    // 1. Render suggestion tags into the container
    function renderSuggestions(suggestions) {
        const label = `<span class="suggestions-label"><i class="fa-solid fa-wand-magic-sparkles"></i> Try:</span>`;
        const tags = suggestions.map(title => {
            const short = title.length > 45 ? title.substring(0, 45) + '...' : title;
            return `<span class="topic-tag" data-full="${title}">${short}</span>`;
        }).join('');
        suggestedContainer.innerHTML = label + tags;

        suggestedContainer.querySelectorAll('.topic-tag').forEach(tag => {
            tag.addEventListener('click', () => {
                searchInput.value = tag.getAttribute('data-full');
                searchInput.focus();
                handleSearch();
            });
        });
    }

    // Show curated high-quality suggestions immediately
    function loadSuggestions() {
        renderSuggestions(DEFAULT_SUGGESTIONS);
    }
    loadSuggestions();

    // 2. Search Interaction
    searchBtn.addEventListener('click', handleSearch);
    searchInput.addEventListener('keypress', (e) => { if (e.key === 'Enter') handleSearch(); });
    
    // New Search — scroll hero back into view
    newSearchBtn.addEventListener('click', (e) => {
        e.preventDefault();
        resultsContainer.classList.remove('visible');
        setTimeout(() => {
            resultsContainer.classList.add('hidden');
            heroSection.classList.remove('hidden');
            heroSection.style.opacity = '1';
            heroSection.style.transform = 'none';
            window.scrollTo({ top: 0, behavior: 'smooth' });
            searchInput.value = '';
            searchInput.focus();
        }, 400);
    });

    async function handleSearch() {
        const query = searchInput.value.trim();
        if (!query) return;

        // Set header query text
        headerQueryText.innerText = query;

        // Transition: Hero -> Dashboard
        heroSection.style.opacity = '0';
        heroSection.style.transform = 'translateY(-30px) scale(0.98)';
        
        setTimeout(() => {
            heroSection.classList.add('hidden');
            resultsContainer.classList.remove('hidden');
            void resultsContainer.offsetWidth; // Force reflow
            resultsContainer.classList.add('visible');
        }, 400);

        // Reset Components - Skeleton State
        papersContainer.innerHTML = Array(3).fill(`
            <div class="paper-card">
                <div class="skeleton" style="height:20px; width:80%; margin-bottom:16px; border-radius:4px;"></div>
                <div style="display:flex; gap:12px; margin-bottom:16px;">
                    <div class="skeleton" style="height:24px; width:60px; border-radius:4px;"></div>
                    <div class="skeleton" style="height:24px; width:80px; border-radius:4px;"></div>
                </div>
                <div class="skeleton" style="height:12px; width:100%; margin-bottom:8px; border-radius:4px;"></div>
                <div class="skeleton" style="height:12px; width:70%; border-radius:4px;"></div>
            </div>
        `).join('');
        
        aiSummaryContent.innerHTML = `
            <div class="skeleton" style="height:14px; width:95%; margin-bottom:12px; border-radius:4px;"></div>
            <div class="skeleton" style="height:14px; width:100%; margin-bottom:12px; border-radius:4px;"></div>
            <div class="skeleton" style="height:14px; width:80%; margin-bottom:20px; border-radius:4px;"></div>
            <div class="skeleton" style="height:14px; width:90%; margin-bottom:12px; border-radius:4px;"></div>
            <div class="skeleton" style="height:14px; width:40%; border-radius:4px;"></div>
        `;

        try {
            const res = await fetch('http://localhost:8000/query', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ query: query, top_k: 5 })
            });

            if (!res.ok) throw new Error("Search Timeout");
            const data = await res.json();
            
            latestPapers = data.retrieved_papers;
            renderPapers(data.retrieved_papers);
            
            // Render the Citation Graph using the predicted links
            if (data.predicted_links && typeof vis !== 'undefined') {
                renderCitationGraph(data.retrieved_papers, data.predicted_links);
            }
            const eventSource = new EventSource(`http://localhost:8000/api/search/stream?query=${encodeURIComponent(query)}`);
            aiSummaryContent.innerHTML = '<div id="streaming-text" style="white-space: pre-wrap;"></div>';
            const streamText = document.getElementById('streaming-text');
            
            let fullText = "";
            eventSource.onmessage = (e) => {
                const chunk = JSON.parse(e.data);
                if (chunk === '[DONE]') return eventSource.close();
                fullText += chunk;
                renderAISummary(fullText, streamText);
            };
            eventSource.onerror = () => eventSource.close();

        } catch (err) {
            aiSummaryContent.innerHTML = `<div style="padding: 20px; border-radius: 12px; background: #FEF2F2; color: #DC2626; border: 1px solid #FCA5A5;">
                <i class="fa-solid fa-triangle-exclamation"></i> Error: ${err.message}
            </div>`;
            papersContainer.innerHTML = '';
        }
    }

    // 3. Render AI Summary Text (with citations)
    function renderAISummary(text, element) {
        // Simple citation parsing
        const html = text
            .replace(/\*\*(.*?)\*\*/g, '<strong style="color: var(--text-primary); font-weight: 600;">$1</strong>')
            .replace(/\[(\d+)\]/g, (match, num) => {
                return `<span class="score-badge">[${num}]</span>`;
            });
        element.innerHTML = html;
        const cardBody = element.parentElement;
        cardBody.scrollTop = cardBody.scrollHeight;
    }

    // 4. Render Context Feed Papers
    function renderPapers(papers) {
        papersContainer.innerHTML = papers.map((p, i) => {
            // Calculate progress bar widths (Max values approximated; clamped to 100%)
            const semPct = Math.min((p.semantic_score || 0) * 100, 100);
            const gnnPct = Math.min((p.gnn_boost || 0) * 100, 100);
            
            return `
            <div class="paper-card" style="cursor: pointer;" onclick="window.open('https://scholar.google.com/scholar?q=' + encodeURIComponent('${p.title.replace(/'/g, "\\'")}'), '_blank')">
                <div class="paper-title">${p.title}</div>
                <div class="paper-tags">
                    <span class="tag tag-rank">Rank #${i + 1}</span>
                    <span class="tag"><i class="fa-regular fa-calendar"></i> ${p.year || '2022'}</span>
                    <span class="tag tag-fusion"><i class="fa-solid fa-bolt"></i> Fusion Score: ${p.fusion_score ? p.fusion_score.toFixed(2) : '0.85'}</span>
                </div>
                
                <div class="paper-snippet">${p.abstract || 'No snippet available for this document.'}</div>
                
                <div class="metrics-breakdown">
                    <div class="metric-row">
                        <div class="metric-label"><i class="fa-solid fa-brain"></i> Semantic Match</div>
                        <div class="metric-bar-bg"><div class="metric-fill semantic" style="width: ${semPct}%"></div></div>
                        <div class="metric-value-text">${semPct.toFixed(0)}%</div>
                    </div>
                    <div class="metric-row">
                        <div class="metric-label"><i class="fa-solid fa-project-diagram"></i> Topology Boost</div>
                        <div class="metric-bar-bg"><div class="metric-fill gnn" style="width: ${gnnPct}%"></div></div>
                        <div class="metric-value-text">+${gnnPct.toFixed(0)}%</div>
                    </div>
                    <div class="metric-row">
                        <div class="metric-label"><i class="fa-solid fa-quote-right"></i> Network Auth</div>
                        <div class="metric-bar-bg"><div class="metric-fill network" style="width: ${Math.min(p.actual_citations / 2, 100)}%"></div></div>
                        <div class="metric-value-text">${p.actual_citations || 0}</div>
                    </div>
                </div>
            </div>
        `}).join('');
    }

    // 5. Render Interactive Citation Graph
    function renderCitationGraph(papers, links) {
        const container = document.getElementById('citation-network-container');
        if (!container) return;

        // Map titles to short distinct labels
        const nodesData = papers.map((p, i) => ({
            id: p.title,
            label: `[${i+1}] ` + (p.title.length > 25 ? p.title.substring(0, 25) + '...' : p.title),
            title: p.title,
            color: { background: '#2563EB', border: '#1E3A8A' },
            font: { color: '#ffffff' }
        }));

        const edgesData = links.map(l => ({
            from: l.source_title,
            to: l.target_title,
            arrows: 'to',
            label: l.confidence.toFixed(2),
            font: { color: '#ffffff', size: 10, align: 'middle' },
            color: { color: 'rgba(124, 58, 237, 0.8)', highlight: '#7C3AED' },
            width: l.confidence * 4
        }));

        const nodes = new vis.DataSet(nodesData);
        const edges = new vis.DataSet(edgesData);
        const data = { nodes, edges };

        const options = {
            nodes: { shape: 'box', margin: 10, borderRadius: 8, shadow: true },
            edges: { smooth: { type: 'continuous' } },
            physics: {
                barnesHut: { gravitationalConstant: -2000, centralGravity: 0.3, springLength: 150 },
                stabilization: { iterations: 100 }
            },
            interaction: { hover: true, tooltipDelay: 200 }
        };

        new vis.Network(container, data, options);
    }
});
