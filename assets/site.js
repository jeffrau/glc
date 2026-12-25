// Older bookmarks pointed to evidence sections on the verification overview.
if (location.pathname.endsWith("/verification.html")) {
    function followEvidenceLink() {
        const id = location.hash.slice(1);
        if (/^[\w-]+$/.test(id) && !document.getElementById(id)) {
            location.replace("inventory.html?q=" + id + "#" + id);
        }
    }
    window.addEventListener("hashchange", followEvidenceLink);
    followEvidenceLink();
}

// Queue the visit on the public site, then load Analytics after the page's own files.
if (location.origin === "https://jeffrau.ca") {
    const measurementId = "G-ZH40EKV8PE";
    window.dataLayer = window.dataLayer || [];
    window.gtag = function gtag() { window.dataLayer.push(arguments); };
    window.gtag("js", new Date());
    window.gtag("config", measurementId);
    window.addEventListener("load", () => {
        const tag = document.createElement("script");
        tag.async = true;
        tag.src = `https://www.googletagmanager.com/gtag/js?id=${measurementId}`;
        document.head.append(tag);
    }, {once: true});
}

// A compact outline on phones. All scripts are readable without JavaScript.
const outline = document.querySelector(".manual aside details");
if (outline && matchMedia("(max-width: 800px)").matches) outline.open = false;

// Tables show −4.1 × 10⁻⁵ with a raised power. A CSV file needs -4.1e-5.
function csvNumber(text) {
    if (text === "✓" || text === "✗") return text === "✓" ? "yes" : "no";
    return text.replace(/^(−?)(\d*\.?\d+)(?: × 10\^(−?\d+))?$/, (_, sign, mantissa, power) =>
        (sign && "-") + mantissa + (power ? "e" + power.replace("−", "-") : ""));
}

// A fraction whose digits are red or bold becomes -7/12. Other formulas stay as they are.
function csvFraction(tex) {
    const plain = tex.replace(/\\textcolor\{#\w+\}|\\textbf/g, "");
    const parts = plain.replace("\\frac", "").split("}{");
    return /^[-{}\d]+$/.test(parts.join("")) && parts.length === 2
        ? parts.map(part => part.replace(/[{}]/g, "")).join("/") : tex;
}

// KaTeX renders visual and accessible copies. Use the original formula only once.
function csvCell(cell) {
    const copy = cell.cloneNode(true);
    for (const power of copy.querySelectorAll("sup")) power.prepend("^");
    for (const formula of copy.querySelectorAll(".katex")) {
        const tex = formula.querySelector('annotation[encoding="application/x-tex"]').textContent;
        formula.replaceWith(csvFraction(tex));
    }
    const text = csvNumber(copy.textContent);
    return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}

for (const figure of document.querySelectorAll(".report .paper-table")) {
    const table = figure.querySelector("table");
    const caption = figure.querySelector("figcaption");
    const label = document.createElement("span");
    label.append(...caption.childNodes);
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-csv";
    button.textContent = "Copy CSV";
    button.title = "Copy " + table.getAttribute("aria-label") + " as CSV";
    button.setAttribute("aria-live", "polite");
    caption.append(label, button);

    let reset, manual;
    button.addEventListener("click", async () => {
        clearTimeout(reset);
        if (manual) {
            manual.remove();
            manual = null;
            button.textContent = "Copy CSV";
            return;
        }
        // Include column headings and all rows, even in a scrollable table.
        const csv = Array.from(table.rows, row => Array.from(row.cells, csvCell).join(",")).join("\r\n");
        try {
            await navigator.clipboard.writeText(csv);
            button.textContent = "Copied";
            reset = setTimeout(() => { button.textContent = "Copy CSV"; }, 2000);
        } catch {
            // Browsers may restrict clipboard access on local previews.
            manual = document.createElement("label");
            manual.className = "manual-csv";
            manual.textContent = "Copy the selected CSV using your browser’s Copy command.";
            const field = document.createElement("textarea");
            field.readOnly = true;
            field.value = csv;
            manual.append(field);
            caption.after(manual);
            button.textContent = "Close";
            field.focus();
            field.select();
        }
    });
}

for (const pre of document.querySelectorAll("pre.python, pre.sh")) {
    const code = pre.querySelector("code");
    const toolbar = document.createElement("div");
    toolbar.className = "code-tools";
    if (navigator.clipboard?.writeText) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = "Copy";
        button.setAttribute("aria-label", "Copy code");
        button.addEventListener("click", async () => {
            try {
                await navigator.clipboard.writeText(code.textContent);
                button.textContent = "Copied";
            } catch {
                button.textContent = "Select manually";
            }
            setTimeout(() => {button.textContent = "Copy";}, 2000);
        });
        toolbar.append(button);
    }
    if (pre.dataset.script) {
        // A download is made on demand from the same text the reader sees.
        const download = document.createElement("button");
        download.type = "button";
        download.textContent = "Download";
        download.addEventListener("click", () => {
            const file = new Blob([code.textContent], {type: "text/x-python;charset=utf-8"});
            const url = URL.createObjectURL(file);
            const anchor = document.createElement("a");
            anchor.download = pre.dataset.script.split("/").pop();
            anchor.href = url;
            anchor.click();
            setTimeout(() => URL.revokeObjectURL(url), 30000);
        });
        toolbar.append(download);
    }
    if (toolbar.childElementCount) {
        const block = document.createElement("div");
        block.className = "code-block";
        pre.replaceWith(block);
        block.append(toolbar,pre);
    }
}
