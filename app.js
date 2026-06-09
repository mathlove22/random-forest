/**
 * 숲을 보는 머신러닝: 앙상블 & 랜덤 포레스트 시뮬레이터
 * Core Logic & UI Controller
 */

// ==========================================
// 1. 의사결정나무 및 앙상블 ML 엔진
// ==========================================

class DecisionTreeNode {
    constructor(depth) {
        this.depth = depth;
        this.isLeaf = false;
        this.splitFeature = null; // 0 for X, 1 for Y
        this.splitValue = null;
        this.prediction = null;   // Leaf node class prediction (0 or 1)
        this.leftChild = null;
        this.rightChild = null;
        this.classDistribution = [0, 0]; // [Class A count, Class B count]
    }
}

class DecisionTreeClassifier {
    constructor(maxDepth = 3, useFeatureBagging = true) {
        this.maxDepth = maxDepth;
        this.useFeatureBagging = useFeatureBagging;
        this.root = null;
    }

    train(points) {
        this.root = new DecisionTreeNode(0);
        this._trainNode(this.root, points);
    }

    _trainNode(node, points) {
        if (points.length === 0) {
            node.isLeaf = true;
            node.prediction = 0;
            return;
        }

        // 클래스 분포 계산
        let count0 = 0;
        let count1 = 0;
        for (let p of points) {
            if (p.label === 0) count0++;
            else count1++;
        }
        node.classDistribution = [count0, count1];

        // 리프 노드 기저 조건 (노드가 순수하거나, 최대 깊이에 도달하거나, 데이터가 부족한 경우)
        if (count0 === 0 || count1 === 0 || node.depth >= this.maxDepth || points.length < 2) {
            node.isLeaf = true;
            node.prediction = count1 > count0 ? 1 : 0;
            return;
        }

        // 최적의 분할 탐색
        let bestGini = Infinity;
        let bestFeature = null;
        let bestValue = null;
        let bestLeft = [];
        let bestRight = [];

        // 피처 배깅 (랜덤 포레스트): 노드 분할 시 무작위로 하나의 특성만 고려
        let featuresToConsider = [0, 1];
        if (this.useFeatureBagging) {
            featuresToConsider = [Math.floor(Math.random() * 2)];
        }

        for (let f of featuresToConsider) {
            let values = points.map(p => f === 0 ? p.x : p.y);
            // 중복 제거 및 정렬
            values = [...new Set(values)].sort((a, b) => a - b);

            // 두 데이터의 중간 지점들을 분할 후보로 설정
            for (let i = 0; i < values.length - 1; i++) {
                let threshold = (values[i] + values[i + 1]) / 2;

                let left = [];
                let right = [];
                for (let p of points) {
                    let val = f === 0 ? p.x : p.y;
                    if (val <= threshold) {
                        left.push(p);
                    } else {
                        right.push(p);
                    }
                }

                if (left.length === 0 || right.length === 0) continue;

                // 지니 불순도(Gini Impurity) 계산
                let giniLeft = this._calculateGini(left);
                let giniRight = this._calculateGini(right);
                let totalGini = (left.length / points.length) * giniLeft + (right.length / points.length) * giniRight;

                if (totalGini < bestGini) {
                    bestGini = totalGini;
                    bestFeature = f;
                    bestValue = threshold;
                    bestLeft = left;
                    bestRight = right;
                }
            }
        }

        // 유효한 분할을 찾지 못한 경우
        if (bestFeature === null) {
            node.isLeaf = true;
            node.prediction = count1 > count0 ? 1 : 0;
            return;
        }

        // 자식 노드 분할
        node.splitFeature = bestFeature;
        node.splitValue = bestValue;
        node.leftChild = new DecisionTreeNode(node.depth + 1);
        node.rightChild = new DecisionTreeNode(node.depth + 1);

        this._trainNode(node.leftChild, bestLeft);
        this._trainNode(node.rightChild, bestRight);
    }

    _calculateGini(points) {
        if (points.length === 0) return 0;
        let count0 = 0;
        let count1 = 0;
        for (let p of points) {
            if (p.label === 0) count0++;
            else count1++;
        }
        let p0 = count0 / points.length;
        let p1 = count1 / points.length;
        return 1 - (p0 * p0 + p1 * p1);
    }

    predict(point) {
        return this._predictNode(this.root, point);
    }

    _predictNode(node, point) {
        if (!node) return 0;
        if (node.isLeaf) {
            return node.prediction;
        }
        let val = node.splitFeature === 0 ? point.x : point.y;
        if (val <= node.splitValue) {
            return this._predictNode(node.leftChild, point);
        } else {
            return this._predictNode(node.rightChild, point);
        }
    }
}

class RandomForestEnsemble {
    constructor(numTrees = 5, maxDepth = 3, bootstrap = true, useFeatureBagging = true) {
        this.numTrees = numTrees;
        this.maxDepth = maxDepth;
        this.bootstrap = bootstrap;
        this.useFeatureBagging = useFeatureBagging;
        this.trees = [];
        this.bootstrapSamples = []; // Store selected indices and counts for visualization
        this.oobAccuracies = [];    // Out-Of-Bag accuracy per tree
    }

    train(points) {
        this.trees = [];
        this.bootstrapSamples = [];
        this.oobAccuracies = [];

        if (points.length === 0) return;

        for (let i = 0; i < this.numTrees; i++) {
            let samplePoints = [];
            let sampleCounts = new Array(points.length).fill(0);
            let inBagIndices = new Set();

            if (this.bootstrap) {
                // 중복 허용 샘플링 (부트스트랩)
                for (let j = 0; j < points.length; j++) {
                    let randIdx = Math.floor(Math.random() * points.length);
                    samplePoints.push(points[randIdx]);
                    sampleCounts[randIdx]++;
                    inBagIndices.add(randIdx);
                }
            } else {
                // 부트스트랩 미적용시 전체 데이터 사용
                samplePoints = [...points];
                for (let j = 0; j < points.length; j++) {
                    sampleCounts[j] = 1;
                    inBagIndices.add(j);
                }
            }

            // 의사결정나무 모델 생성 및 훈련
            let tree = new DecisionTreeClassifier(this.maxDepth, this.useFeatureBagging);
            tree.train(samplePoints);

            this.trees.push(tree);
            this.bootstrapSamples.push({
                counts: sampleCounts,
                inBagIndices: inBagIndices
            });

            // OOB (Out-of-Bag) 검증 세트 구축 및 정확도 계산
            let oobPoints = [];
            for (let idx = 0; idx < points.length; idx++) {
                if (!inBagIndices.has(idx)) {
                    oobPoints.push(points[idx]);
                }
            }

            if (oobPoints.length > 0 && this.bootstrap) {
                let correct = 0;
                for (let p of oobPoints) {
                    if (tree.predict(p) === p.label) {
                        correct++;
                    }
                }
                let accuracy = correct / oobPoints.length;
                this.oobAccuracies.push(accuracy);
            } else {
                this.oobAccuracies.push(null); // OOB 없음
            }
        }
    }

    predictVotes(point) {
        if (this.trees.length === 0) return [0, 0];
        let votes = [0, 0];
        for (let tree of this.trees) {
            let pred = tree.predict(point);
            votes[pred]++;
        }
        return votes;
    }

    predict(point) {
        let votes = this.predictVotes(point);
        return votes[1] > votes[0] ? 1 : 0;
    }
}

// ==========================================
// 2. 프리셋 데이터셋 제너레이터
// ==========================================

const Presets = {
    linear: () => {
        let points = [];
        // Class A: Top-Left area
        for (let i = 0; i < 15; i++) {
            points.push({ x: 0.15 + Math.random() * 0.3, y: 0.15 + Math.random() * 0.3, label: 0 });
        }
        // Class B: Bottom-Right area
        for (let i = 0; i < 15; i++) {
            points.push({ x: 0.55 + Math.random() * 0.3, y: 0.55 + Math.random() * 0.3, label: 1 });
        }
        return points;
    },
    circular: () => {
        let points = [];
        // Class B: Inner circle
        for (let i = 0; i < 15; i++) {
            let r = Math.random() * 0.2;
            let theta = Math.random() * Math.PI * 2;
            points.push({ x: 0.5 + r * Math.cos(theta), y: 0.5 + r * Math.sin(theta), label: 1 });
        }
        // Class A: Outer Ring
        for (let i = 0; i < 25; i++) {
            let r = 0.32 + Math.random() * 0.13;
            let theta = Math.random() * Math.PI * 2;
            points.push({ x: 0.5 + r * Math.cos(theta), y: 0.5 + r * Math.sin(theta), label: 0 });
        }
        return points;
    },
    moons: () => {
        let points = [];
        // Top moon (Class A)
        for (let i = 0; i < 18; i++) {
            let theta = Math.random() * Math.PI; // 0 to 180 deg
            let r = 0.25 + Math.random() * 0.08;
            points.push({
                x: 0.4 + r * Math.cos(theta),
                y: 0.4 - r * Math.sin(theta),
                label: 0
            });
        }
        // Bottom moon (Class B)
        for (let i = 0; i < 18; i++) {
            let theta = Math.random() * Math.PI;
            let r = 0.25 + Math.random() * 0.08;
            points.push({
                x: 0.6 - r * Math.cos(theta),
                y: 0.5 + r * Math.sin(theta),
                label: 1
            });
        }
        return points;
    },
    noise: () => {
        let points = [];
        // Normal linear separator with some noise outliers
        for (let i = 0; i < 12; i++) {
            points.push({ x: 0.2 + Math.random() * 0.3, y: 0.2 + Math.random() * 0.3, label: 0 });
        }
        for (let i = 0; i < 12; i++) {
            points.push({ x: 0.5 + Math.random() * 0.3, y: 0.5 + Math.random() * 0.3, label: 1 });
        }
        // Add 2 strong noise outliers
        points.push({ x: 0.75, y: 0.25, label: 0 }); // Red point in blue zone
        points.push({ x: 0.25, y: 0.75, label: 1 }); // Blue point in red zone
        return points;
    }
};

// ==========================================
// 3. UI 애플리케이션 컨트롤러
// ==========================================

class App {
    constructor() {
        // State
        this.points = [];
        this.numTrees = 5;
        this.maxDepth = 3;
        this.bootstrap = true;
        this.useFeatureBagging = true;
        this.currentClass = 0; // 0: Class A (Red), 1: Class B (Blue)
        
        this.focusedTreeIndex = null; // null for ensemble, 0+ for specific tree
        this.hoverCoord = null;       // Mouse hover position in [0, 1] space

        this.ensemble = new RandomForestEnsemble();

        // DOM Elements
        this.boundaryCanvas = document.getElementById('boundary-canvas');
        this.pointsCanvas = document.getElementById('points-canvas');
        this.btnClassA = document.getElementById('btn-class-a');
        this.btnClassB = document.getElementById('btn-class-b');
        this.presetSelect = document.getElementById('preset-select');
        this.btnClear = document.getElementById('btn-clear');
        
        // Sliders & Toggles
        this.sliderTrees = document.getElementById('param-num-trees');
        this.sliderDepth = document.getElementById('param-max-depth');
        this.toggleBootstrap = document.getElementById('param-bootstrap');
        this.toggleFeatureBagging = document.getElementById('param-feature-bagging');
        
        // Badge Values
        this.valTrees = document.getElementById('val-num-trees');
        this.valDepth = document.getElementById('val-max-depth');

        // Step outputs
        this.origDataCountEl = document.getElementById('orig-data-count');
        this.bootstrapVisualsEl = document.getElementById('bootstrap-visuals');
        this.treesContainerEl = document.getElementById('trees-container');
        this.btnShowEnsemble = document.getElementById('btn-show-ensemble');
        
        // Real-time voting outputs
        this.voteBarA = document.getElementById('vote-bar-a');
        this.voteBarB = document.getElementById('vote-bar-b');
        this.voteCountA = document.getElementById('vote-count-a');
        this.voteCountB = document.getElementById('vote-count-b');
        this.votingVerdict = document.getElementById('voting-verdict');
        this.canvasTooltip = document.getElementById('canvas-tooltip');

        this.initEvents();
        
        // Load default preset
        this.loadPreset('circular');
    }

    initEvents() {
        // Class selection
        this.btnClassA.addEventListener('click', () => this.setClass(0));
        this.btnClassB.addEventListener('click', () => this.setClass(1));

        // Presets & actions
        this.presetSelect.addEventListener('change', (e) => this.loadPreset(e.target.value));
        this.btnClear.addEventListener('click', () => this.clearPoints());

        // Parameter Sliders
        this.sliderTrees.addEventListener('input', (e) => {
            this.numTrees = parseInt(e.target.value);
            this.valTrees.textContent = this.numTrees;
            this.updateModel();
        });
        this.sliderDepth.addEventListener('input', (e) => {
            this.maxDepth = parseInt(e.target.value);
            this.valDepth.textContent = this.maxDepth;
            this.updateModel();
        });

        // Toggles
        this.toggleBootstrap.addEventListener('change', (e) => {
            this.bootstrap = e.target.checked;
            this.updateModel();
        });
        this.toggleFeatureBagging.addEventListener('change', (e) => {
            this.useFeatureBagging = e.target.checked;
            this.updateModel();
        });

        // Ensemble vs Tree focus toggle
        this.btnShowEnsemble.addEventListener('click', () => {
            this.focusTree(null);
        });

        // Canvas interactions
        this.pointsCanvas.addEventListener('click', (e) => this.handleCanvasClick(e));
        this.pointsCanvas.addEventListener('mousemove', (e) => this.handleCanvasMouseMove(e));
        this.pointsCanvas.addEventListener('mouseleave', () => this.handleCanvasMouseLeave());

        // Mission buttons
        document.querySelectorAll('.btn-mission-action').forEach(btn => {
            btn.addEventListener('click', (e) => {
                let missionId = parseInt(e.target.getAttribute('data-mission'));
                this.setupMission(missionId);
            });
        });
    }

    setClass(label) {
        this.currentClass = label;
        if (label === 0) {
            this.btnClassA.classList.add('active');
            this.btnClassB.classList.remove('active');
        } else {
            this.btnClassB.classList.add('active');
            this.btnClassA.classList.remove('active');
        }
    }

    loadPreset(name) {
        if (name === 'custom') {
            this.points = [];
        } else if (Presets[name]) {
            this.points = Presets[name]();
        }
        this.focusedTreeIndex = null;
        this.updateModel();
    }

    clearPoints() {
        this.points = [];
        this.focusedTreeIndex = null;
        this.presetSelect.value = 'custom';
        this.updateModel();
    }

    handleCanvasClick(e) {
        const rect = this.pointsCanvas.getBoundingClientRect();
        const rawX = e.clientX - rect.left;
        const rawY = e.clientY - rect.top;
        
        // Convert to [0, 1] relative coordinates
        const x = rawX / rect.width;
        const y = rawY / rect.height;

        // Check if clicked close to an existing point (within 12px radius)
        let clickedPointIdx = -1;
        const clickRadius = 12 / this.pointsCanvas.width;

        for (let i = 0; i < this.points.length; i++) {
            let dist = Math.hypot(this.points[i].x - x, this.points[i].y - y);
            if (dist < clickRadius) {
                clickedPointIdx = i;
                break;
            }
        }

        if (clickedPointIdx > -1) {
            // Delete the point
            this.points.splice(clickedPointIdx, 1);
            this.presetSelect.value = 'custom';
        } else {
            // Add a new point
            this.points.push({ x, y, label: this.currentClass });
            if (this.presetSelect.value !== 'custom') {
                this.presetSelect.value = 'custom';
            }
        }

        this.updateModel();
    }

    handleCanvasMouseMove(e) {
        const rect = this.pointsCanvas.getBoundingClientRect();
        const rawX = e.clientX - rect.left;
        const rawY = e.clientY - rect.top;
        
        const x = rawX / rect.width;
        const y = rawY / rect.height;
        this.hoverCoord = { x, y };

        this.updateRealtimeVoting(x, y);
        this.drawPoints();

        // Tooltip rendering
        this.canvasTooltip.classList.remove('hidden');
        this.canvasTooltip.style.left = `${e.clientX - rect.left + 15}px`;
        this.canvasTooltip.style.top = `${e.clientY - rect.top + 15}px`;
    }

    handleCanvasMouseLeave() {
        this.hoverCoord = null;
        this.canvasTooltip.classList.add('hidden');
        this.drawPoints();
        this.resetVotingPanel();
    }

    updateRealtimeVoting(x, y) {
        if (this.points.length === 0 || this.ensemble.trees.length === 0) return;

        let votes = this.ensemble.predictVotes({ x, y });
        let total = votes[0] + votes[1];
        
        let pctA = total > 0 ? (votes[0] / total) * 100 : 50;
        let pctB = total > 0 ? (votes[1] / total) * 100 : 50;

        // Update progress bars
        this.voteBarA.style.width = `${pctA}%`;
        this.voteBarB.style.width = `${pctB}%`;
        
        this.voteCountA.textContent = `${votes[0]}표`;
        this.voteCountB.textContent = `${votes[1]}표`;

        // Update tooltip content
        const bodyContent = `
            <div>빨강 트리 투표: <strong>${votes[0]}표</strong> (${pctA.toFixed(0)}%)</div>
            <div>파랑 트리 투표: <strong>${votes[1]}표</strong> (${pctB.toFixed(0)}%)</div>
        `;
        this.canvasTooltip.querySelector('.tooltip-body').innerHTML = bodyContent;

        // Verdict output
        let predClassText = '';
        if (votes[0] > votes[1]) {
            predClassText = '<span class="verdict-text class-a">빨강 (Class A)</span>';
        } else if (votes[1] > votes[0]) {
            predClassText = '<span class="verdict-text class-b">파랑 (Class B)</span>';
        } else {
            predClassText = '<span>동점 (예측 보류)</span>';
        }
        
        this.votingVerdict.innerHTML = `마우스 위치 예측: ${predClassText} (${votes[0]} : ${votes[1]} 투표 결과)`;
    }

    resetVotingPanel() {
        this.voteBarA.style.width = `50%`;
        this.voteBarB.style.width = `50%`;
        this.voteCountA.textContent = `0표`;
        this.voteCountB.textContent = `0표`;
        this.votingVerdict.innerHTML = `마우스 위치 예측: <span class="verdict-text">-</span>`;
    }

    updateModel() {
        // Instantiate and train the model
        this.ensemble.numTrees = this.numTrees;
        this.ensemble.maxDepth = this.maxDepth;
        this.ensemble.bootstrap = this.bootstrap;
        this.ensemble.useFeatureBagging = this.useFeatureBagging;

        // Retrain
        this.ensemble.train(this.points);

        // UI Updates
        this.origDataCountEl.textContent = this.points.length;
        
        // Refresh Steps Visualizers
        this.renderBootstrapStep();
        this.renderTreesList();
        this.drawDecisionBoundary();
        this.drawPoints();
        this.checkMissions();
    }

    focusTree(index) {
        this.focusedTreeIndex = index;
        
        // Highlight active tree in sidebar
        const treeCards = this.treesContainerEl.querySelectorAll('.tree-card');
        treeCards.forEach((card, idx) => {
            if (idx === index) {
                card.classList.add('focused');
            } else {
                card.classList.remove('focused');
            }
        });

        if (index === null) {
            this.btnShowEnsemble.classList.add('active');
            this.btnShowEnsemble.textContent = "최종 앙상블 결정 경계 보기 (활성화됨)";
        } else {
            this.btnShowEnsemble.classList.remove('active');
            this.btnShowEnsemble.textContent = "최종 앙상블 결정 경계 보기";
        }

        // Re-render
        this.renderBootstrapStep();
        this.drawDecisionBoundary();
        this.drawPoints();
    }

    renderBootstrapStep() {
        this.bootstrapVisualsEl.innerHTML = '';

        if (this.points.length === 0) {
            this.bootstrapVisualsEl.innerHTML = '<p class="text-muted" style="font-size:0.75rem;">시각화할 샘플이 없습니다. 먼저 데이터 포인트를 배치하세요.</p>';
            return;
        }

        if (this.focusedTreeIndex === null) {
            this.bootstrapVisualsEl.innerHTML = '<p style="font-size:0.78rem;">앙상블 전체 보기 모드입니다. 아래 개별 나무 카드를 클릭하면, 해당 나무의 부트스트랩 샘플링 구성을 확인할 수 있습니다.</p>';
            return;
        }

        const sampleInfo = this.ensemble.bootstrapSamples[this.focusedTreeIndex];
        if (!sampleInfo) return;

        // Create mini bootstrap cells
        for (let idx = 0; idx < this.points.length; idx++) {
            const count = sampleInfo.counts[idx];
            const point = this.points[idx];
            
            const cell = document.createElement('div');
            cell.className = `bs-bag-mini ${point.label === 0 ? 'class-a-dot' : 'class-b-dot'}`;
            
            if (count > 0) {
                cell.classList.add('active');
                cell.textContent = count > 1 ? `x${count}` : '1';
                cell.style.boxShadow = `0 0 6px ${point.label === 0 ? 'var(--accent-a)' : 'var(--accent-b)'}`;
            } else {
                cell.style.opacity = '0.25';
                cell.style.borderStyle = 'dashed';
                cell.textContent = '0';
            }
            cell.title = `포인트 #${idx + 1} (${point.label === 0 ? '빨강' : '파랑'}) - 샘플링 횟수: ${count}회`;
            this.bootstrapVisualsEl.appendChild(cell);
        }
    }

    renderTreesList() {
        this.treesContainerEl.innerHTML = '';
        
        if (this.points.length === 0) {
            this.treesContainerEl.innerHTML = '<div style="grid-column: 1/-1; text-align: center; color: var(--text-muted); font-size:0.8rem; padding: 12px;">데이터를 먼저 추가하세요.</div>';
            return;
        }

        this.ensemble.trees.forEach((tree, idx) => {
            const card = document.createElement('div');
            card.className = 'tree-card';
            if (this.focusedTreeIndex === idx) {
                card.classList.add('focused');
            }

            const oobAcc = this.ensemble.oobAccuracies[idx];
            let oobText = 'OOB: -';
            if (oobAcc !== null && oobAcc !== undefined) {
                oobText = `OOB: ${(oobAcc * 100).toFixed(0)}%`;
            } else if (!this.bootstrap) {
                oobText = 'OOB 없음';
            }

            card.innerHTML = `
                <div class="tree-icon">🌳</div>
                <div class="tree-name">나무 ${idx + 1}</div>
                <div class="tree-acc">${oobText}</div>
            `;

            card.addEventListener('click', () => this.focusTree(idx));
            this.treesContainerEl.appendChild(card);
        });

        // Set steps active classes
        document.getElementById('step-bootstrap').classList.toggle('active', this.focusedTreeIndex !== null);
        document.getElementById('step-trees').classList.toggle('active', this.points.length > 0);
        document.getElementById('step-voting').classList.toggle('active', this.focusedTreeIndex === null && this.points.length > 0);
    }

    drawDecisionBoundary() {
        const ctx = this.boundaryCanvas.getContext('2d');
        const w = this.boundaryCanvas.width;
        const h = this.boundaryCanvas.height;

        ctx.clearRect(0, 0, w, h);

        if (this.points.length === 0 || this.ensemble.trees.length === 0) {
            // Draw placeholder grid background
            ctx.fillStyle = '#111827';
            ctx.fillRect(0, 0, w, h);
            ctx.strokeStyle = 'rgba(255,255,255,0.02)';
            ctx.lineWidth = 1;
            for (let i = 0; i < w; i += 20) {
                ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, h); ctx.stroke();
                ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(w, i); ctx.stroke();
            }
            return;
        }

        // Draw decision boundary pixel grid
        const gridSize = 90; // Resolution of grid
        const cellW = w / gridSize;
        const cellH = h / gridSize;

        for (let r = 0; r < gridSize; r++) {
            for (let c = 0; c < gridSize; c++) {
                // Midpoint of grid cell
                const x = (c + 0.5) / gridSize;
                const y = (r + 0.5) / gridSize;

                let predProb = 0; // Probability of class 1 (Blue)

                if (this.focusedTreeIndex !== null) {
                    // Specific Tree Boundary
                    const tree = this.ensemble.trees[this.focusedTreeIndex];
                    predProb = tree.predict({ x, y });
                } else {
                    // Ensemble Blended Boundary
                    let votes = this.ensemble.predictVotes({ x, y });
                    let total = votes[0] + votes[1];
                    predProb = total > 0 ? votes[1] / total : 0.5;
                }

                // Color formulation
                let fillColor = '';
                if (predProb > 0.5) {
                    // Class B (Blue)
                    let opacity = (predProb - 0.5) * 2 * 0.42; // scale to max ~0.42 opacity
                    fillColor = `rgba(46, 134, 222, ${opacity})`;
                } else if (predProb < 0.5) {
                    // Class A (Red)
                    let opacity = (0.5 - predProb) * 2 * 0.42;
                    fillColor = `rgba(255, 71, 87, ${opacity})`;
                } else {
                    fillColor = 'transparent';
                }

                ctx.fillStyle = fillColor;
                ctx.fillRect(c * cellW - 0.5, r * cellH - 0.5, cellW + 1, cellH + 1); // overlap slightly to prevent lines
            }
        }

        // Draw helper grid lines (subtle)
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.03)';
        ctx.lineWidth = 0.5;
        for (let i = 0; i < w; i += 40) {
            ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, h); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(w, i); ctx.stroke();
        }
    }

    drawPoints() {
        const ctx = this.pointsCanvas.getContext('2d');
        const w = this.pointsCanvas.width;
        const h = this.pointsCanvas.height;

        ctx.clearRect(0, 0, w, h);

        const activeBootstrapSample = this.focusedTreeIndex !== null ? this.ensemble.bootstrapSamples[this.focusedTreeIndex] : null;

        this.points.forEach((point, idx) => {
            const rawX = point.x * w;
            const rawY = point.y * h;

            let opacity = 1;
            let displayCount = 1;
            let isOOB = false;

            if (activeBootstrapSample) {
                const countInBag = activeBootstrapSample.counts[idx];
                if (countInBag === 0) {
                    opacity = 0.25; // OOB points are dimmed
                    isOOB = true;
                } else {
                    displayCount = countInBag;
                }
            }

            // Draw outer neon glow
            ctx.save();
            ctx.globalAlpha = opacity;
            ctx.beginPath();
            ctx.arc(rawX, rawY, 11, 0, Math.PI * 2);
            ctx.shadowBlur = 10;
            ctx.shadowColor = point.label === 0 ? 'var(--accent-a)' : 'var(--accent-b)';
            ctx.fillStyle = 'rgba(0,0,0,0.1)';
            ctx.fill();
            ctx.restore();

            // Draw core point
            ctx.beginPath();
            ctx.arc(rawX, rawY, 8, 0, Math.PI * 2);
            ctx.fillStyle = point.label === 0 ? 'var(--accent-a)' : 'var(--accent-b)';
            ctx.lineWidth = 2;
            
            if (isOOB) {
                // dashed outline for OOB
                ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
                ctx.setLineDash([2, 2]);
            } else {
                ctx.strokeStyle = '#ffffff';
                ctx.setLineDash([]);
            }
            ctx.globalAlpha = opacity;
            ctx.fill();
            ctx.stroke();

            // Frequency count label for Bootstrap duplicates
            if (displayCount > 1) {
                ctx.fillStyle = '#ffffff';
                ctx.font = `bold 9px var(--font-display)`;
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText(`+${displayCount - 1}`, rawX, rawY);
            }
        });

        // Draw crosshair/visual aid if hovering
        if (this.hoverCoord) {
            const hX = this.hoverCoord.x * w;
            const hY = this.hoverCoord.y * h;

            ctx.save();
            ctx.strokeStyle = 'rgba(99, 102, 241, 0.4)';
            ctx.setLineDash([4, 4]);
            ctx.lineWidth = 1;
            
            // X & Y lines intersecting at cursor
            ctx.beginPath(); ctx.moveTo(hX, 0); ctx.lineTo(hX, h); ctx.stroke();
            ctx.beginPath(); ctx.moveTo(0, hY); ctx.lineTo(w, hY); ctx.stroke();

            // Draw cursor ring
            ctx.beginPath();
            ctx.arc(hX, hY, 14, 0, Math.PI * 2);
            ctx.strokeStyle = 'var(--accent-indigo)';
            ctx.lineWidth = 1.5;
            ctx.setLineDash([]);
            ctx.stroke();
            ctx.restore();
        }
    }

    setupMission(missionId) {
        if (missionId === 1) {
            // Mission 1: Overfitting
            this.loadPreset('moons');
            this.numTrees = 1;
            this.maxDepth = 6;
            this.bootstrap = true;
            this.useFeatureBagging = false;
        } else if (missionId === 2) {
            // Mission 2: Ensemble power
            this.loadPreset('moons');
            this.numTrees = 15;
            this.maxDepth = 4;
            this.bootstrap = true;
            this.useFeatureBagging = true;
        } else if (missionId === 3) {
            // Mission 3: Bootstrap magic
            this.loadPreset('circular');
            this.numTrees = 5;
            this.maxDepth = 3;
            this.bootstrap = false;
            this.useFeatureBagging = true;
        }

        // Synchronize sliders and toggles with state
        this.sliderTrees.value = this.numTrees;
        this.valTrees.textContent = this.numTrees;
        this.sliderDepth.value = this.maxDepth;
        this.valDepth.textContent = this.maxDepth;
        this.toggleBootstrap.checked = this.bootstrap;
        this.toggleFeatureBagging.checked = this.useFeatureBagging;

        this.focusedTreeIndex = null;
        this.updateModel();
    }

    checkMissions() {
        // Mission 1 Check: moons dataset, 1 tree, max depth 6
        const m1 = document.getElementById('mission-1');
        const isMoons = this.presetSelect.value === 'moons' || this.points.length === 36; // 36 points in moons preset
        if (isMoons && this.numTrees === 1 && this.maxDepth === 6) {
            m1.classList.add('completed');
            m1.querySelector('.mission-status').textContent = '완료';
            m1.querySelector('.mission-status').style.backgroundColor = 'rgba(16, 185, 129, 0.15)';
            m1.querySelector('.mission-status').style.color = 'var(--accent-forest)';
            m1.querySelector('.mission-status').style.borderColor = 'rgba(16, 185, 129, 0.3)';
        } else {
            m1.classList.remove('completed');
            m1.querySelector('.mission-status').textContent = '미완료';
            m1.querySelector('.mission-status').style.backgroundColor = '';
            m1.querySelector('.mission-status').style.color = '';
            m1.querySelector('.mission-status').style.borderColor = '';
        }

        // Mission 2 Check: moons dataset, trees >= 12, max depth <= 4
        const m2 = document.getElementById('mission-2');
        if (isMoons && this.numTrees >= 12 && this.maxDepth <= 4 && this.bootstrap) {
            m2.classList.add('completed');
            m2.querySelector('.mission-status').textContent = '완료';
            m2.querySelector('.mission-status').style.backgroundColor = 'rgba(16, 185, 129, 0.15)';
            m2.querySelector('.mission-status').style.color = 'var(--accent-forest)';
            m2.querySelector('.mission-status').style.borderColor = 'rgba(16, 185, 129, 0.3)';
        } else {
            m2.classList.remove('completed');
            m2.querySelector('.mission-status').textContent = '미완료';
            m2.querySelector('.mission-status').style.backgroundColor = '';
            m2.querySelector('.mission-status').style.color = '';
            m2.querySelector('.mission-status').style.borderColor = '';
        }

        // Mission 3 Check: bootstrap OFF, trees >= 3
        const m3 = document.getElementById('mission-3');
        if (!this.bootstrap && this.numTrees >= 3 && this.points.length > 5) {
            m3.classList.add('completed');
            m3.querySelector('.mission-status').textContent = '완료';
            m3.querySelector('.mission-status').style.backgroundColor = 'rgba(16, 185, 129, 0.15)';
            m3.querySelector('.mission-status').style.color = 'var(--accent-forest)';
            m3.querySelector('.mission-status').style.borderColor = 'rgba(16, 185, 129, 0.3)';
        } else {
            m3.classList.remove('completed');
            m3.querySelector('.mission-status').textContent = '미완료';
            m3.querySelector('.mission-status').style.backgroundColor = '';
            m3.querySelector('.mission-status').style.color = '';
            m3.querySelector('.mission-status').style.borderColor = '';
        }
    }
}

// Instantiate App on Load
window.addEventListener('DOMContentLoaded', () => {
    window.app = new App();
});
