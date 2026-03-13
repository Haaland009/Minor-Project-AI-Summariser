/**
 * main.js
 * =======
 * Frontend logic for the AI Document Summarizer.
 *
 * Handles:
 *   - Drag-and-drop file upload with visual feedback
 *   - Tab switching between File Upload and URL input
 *   - Async POST to /api/summarize with FormData
 *   - Loading state management
 *   - Summary rendering with stats and copy-to-clipboard
 */

// =========================================================================
// DOM References
// =========================================================================
const dropZone       = document.getElementById('dropZone');
const fileInput      = document.getElementById('fileInput');
const filePreview    = document.getElementById('filePreview');
const fileName       = document.getElementById('fileName');
const fileSize       = document.getElementById('fileSize');
const removeFileBtn  = document.getElementById('removeFileBtn');
const urlInput       = document.getElementById('urlInput');
const methodSelect   = document.getElementById('methodSelect');
const typeSelect     = document.getElementById('typeSelect');
const summarizeBtn   = document.getElementById('summarizeBtn');
const resultCard     = document.getElementById('resultCard');
const statsRow       = document.getElementById('statsRow');
const summaryOutput  = document.getElementById('summaryOutput');
const copyBtn        = document.getElementById('copyBtn');
const errorAlert     = document.getElementById('errorAlert');
const errorMessage   = document.getElementById('errorMessage');

// Track the currently selected file
let selectedFile = null;

// =========================================================================
// Drag & Drop
// =========================================================================
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
});

dropZone.addEventListener('dragleave', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileSelection(files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileSelection(e.target.files[0]);
    }
});

// =========================================================================
// File Handling
// =========================================================================
/**
 * Validate and display the selected file.
 * @param {File} file - The file object from input or drop.
 */
function handleFileSelection(file) {
    const allowedTypes = ['.pdf', '.docx', '.txt'];
    const ext = '.' + file.name.split('.').pop().toLowerCase();

    if (!allowedTypes.includes(ext)) {
        showError(`Unsupported file type "${ext}". Allowed: ${allowedTypes.join(', ')}`);
        return;
    }

    // 16 MB limit
    if (file.size > 16 * 1024 * 1024) {
        showError('File is too large. Maximum size is 16 MB.');
        return;
    }

    selectedFile = file;

    // Show preview
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);
    filePreview.classList.remove('d-none');
    dropZone.style.display = 'none';

    hideError();
}

/**
 * Remove the selected file and reset the UI.
 */
removeFileBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    filePreview.classList.add('d-none');
    dropZone.style.display = '';
});

/**
 * Format bytes into a human-readable string.
 * @param {number} bytes
 * @returns {string}
 */
function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// =========================================================================
// Summarize Action
// =========================================================================
summarizeBtn.addEventListener('click', handleSummarize);

async function handleSummarize() {
    // Determine which input tab is active
    const fileTabActive = document.getElementById('file-tab').classList.contains('active');
    const url = urlInput.value.trim();

    // Validate input
    if (fileTabActive && !selectedFile) {
        showError('Please upload a document first.');
        return;
    }

    if (!fileTabActive && !url) {
        showError('Please enter a URL to summarize.');
        return;
    }

    // Build FormData
    const formData = new FormData();
    formData.append('method', methodSelect.value);
    formData.append('summary_type', typeSelect.value);

    if (fileTabActive && selectedFile) {
        formData.append('document', selectedFile);
    } else {
        formData.append('url', url);
    }

    // UI → loading state
    setLoading(true);
    hideError();
    resultCard.classList.add('d-none');

    try {
        const response = await fetch('/api/summarize', {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (!response.ok || data.error) {
            showError(data.error || 'Something went wrong. Please try again.');
            return;
        }

        renderResult(data);
    } catch (err) {
        console.error('Summarization failed:', err);
        showError('Network error. Please check your connection and try again.');
    } finally {
        setLoading(false);
    }
}

// =========================================================================
// Loading State
// =========================================================================
function setLoading(isLoading) {
    const btnText    = summarizeBtn.querySelector('.btn-text');
    const btnLoading = summarizeBtn.querySelector('.btn-loading');

    if (isLoading) {
        summarizeBtn.disabled = true;
        btnText.classList.add('d-none');
        btnLoading.classList.remove('d-none');
    } else {
        summarizeBtn.disabled = false;
        btnText.classList.remove('d-none');
        btnLoading.classList.add('d-none');
    }
}

// =========================================================================
// Render Results
// =========================================================================
/**
 * Display the summarization result in the result card.
 * @param {Object} data - API response containing summary and metadata.
 */
function renderResult(data) {
    // Build stats badges
    const methodLabel = data.method === 'extractive'
        ? '⚡ Extractive (TextRank)'
        : '🧠 Abstractive (BART)';

    const reduction = data.original_word_count > 0
        ? Math.round((1 - data.summary_word_count / data.original_word_count) * 100)
        : 0;

    statsRow.innerHTML = `
        <span class="stat-badge method">${methodLabel}</span>
        <span class="stat-badge">
            <i class="bi bi-file-text"></i>
            ${data.original_word_count.toLocaleString()} → ${data.summary_word_count.toLocaleString()} words
        </span>
        <span class="stat-badge reduction">
            <i class="bi bi-graph-down-arrow"></i>
            ${reduction}% reduction
        </span>
    `;

    // Render summary text
    if (data.summary_type === 'bullet') {
        const lines = data.summary.split('\n').filter(l => l.trim());
        summaryOutput.innerHTML = lines
            .map(line => `<span class="bullet-item">${escapeHtml(line)}</span>`)
            .join('');
    } else {
        summaryOutput.textContent = data.summary;
    }

    // Show the result card with animation
    resultCard.classList.remove('d-none');
    resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// =========================================================================
// Copy to Clipboard
// =========================================================================
copyBtn.addEventListener('click', async () => {
    const text = summaryOutput.textContent;

    try {
        await navigator.clipboard.writeText(text);
        copyBtn.innerHTML = '<i class="bi bi-check-lg me-1"></i>Copied!';
        copyBtn.classList.add('copied');

        setTimeout(() => {
            copyBtn.innerHTML = '<i class="bi bi-clipboard me-1"></i>Copy';
            copyBtn.classList.remove('copied');
        }, 2000);
    } catch {
        // Fallback for older browsers
        const textarea = document.createElement('textarea');
        textarea.value = text;
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        document.body.removeChild(textarea);

        copyBtn.innerHTML = '<i class="bi bi-check-lg me-1"></i>Copied!';
        copyBtn.classList.add('copied');
        setTimeout(() => {
            copyBtn.innerHTML = '<i class="bi bi-clipboard me-1"></i>Copy';
            copyBtn.classList.remove('copied');
        }, 2000);
    }
});

// =========================================================================
// Error Handling
// =========================================================================
function showError(message) {
    errorMessage.textContent = message;
    errorAlert.classList.remove('d-none');
    errorAlert.classList.add('show');
    errorAlert.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function hideError() {
    errorAlert.classList.add('d-none');
    errorAlert.classList.remove('show');
}

// =========================================================================
// Utilities
// =========================================================================
/**
 * Escape HTML characters to prevent XSS.
 * @param {string} str
 * @returns {string}
 */
function escapeHtml(str) {
    const div = document.createElement('div');
    div.appendChild(document.createTextNode(str));
    return div.innerHTML;
}
