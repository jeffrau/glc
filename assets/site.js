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
