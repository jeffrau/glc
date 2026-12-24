// Progressive enhancement. All citations and links are in the exported HTML.
const form = document.querySelector(".filters");
const {q, topic, scope} = form.elements;
const order = document.querySelector("#order");
const list = document.querySelector("#results");
const pages = document.querySelector(".pages");
const prev = document.querySelector("#prev");
const next = document.querySelector("#next");
const pageSize = 20;
const normalize = text => text.toLowerCase().normalize("NFKD")
    .replace(/\p{M}/gu, "").replace(/mueller/g, "muller")
    .replace(/[^\p{L}\p{N}]+/gu, " ").trim();
const articles = [...list.children].map(node => {
    const heading = node.querySelector("h3").cloneNode(true);
    heading.querySelectorAll(".katex-mathml").forEach(element => element.remove());
    const title = heading.textContent;
    const links = [...node.querySelectorAll(".sources a[href^='https:']")].map(a => decodeURI(a.href));
    const text = [node.querySelector(".year").textContent, title, node.dataset.ids,
        node.querySelector(".citation > div").textContent, node.querySelector(".pub").textContent,
        node.dataset.topics, ...links].join(" ");
    return {node, title, text: normalize(text)};
});
let page = 1;
function render(save = true) {
    const terms = normalize(q.value).split(" ");
    const matches = articles.filter(({node, text}) =>
        (!topic.value || node.dataset.topics.split("|").includes(topic.value)) &&
        (!scope.value || (scope.value === "points" ? node.dataset.points === "yes" :
            scope.value === "maps" ? node.dataset.maps === "yes" :
            scope.value === "outside" ? node.dataset.outside === "yes" :
            scope.value === "multiple" ? Number(node.dataset.count) > 1 : node.dataset.scope === scope.value)) &&
        terms.every(term => text.includes(term)));
    if (order.value === "old") matches.reverse();
    if (order.value === "title") matches.sort((a,b) => a.title.localeCompare(b.title, "en"));
    const total = Math.ceil(matches.length / pageSize);
    page = Math.max(1, Math.min(page, total));
    const start = (page-1)*pageSize, end = Math.min(start+pageSize, matches.length);
    list.replaceChildren(...matches.slice(start, end).map(item => item.node));
    document.querySelector("#count").textContent = (total > 1 ? (start+1)+"–"+end+" of " : "") +
        matches.length + (matches.length === 1 ? " publication" : " publications");
    document.querySelector(".empty").hidden = matches.length !== 0;
    pages.hidden = total < 2;
    prev.disabled = page <= 1;
    next.disabled = page >= total;
    pages.querySelector("span").textContent = "Page "+page+" of "+total;
    if (save) {
        const url = new URL(location.href);
        url.search = "";
        url.hash = "";
        for (const [key,value] of Object.entries({q:q.value, topic:topic.value, scope:scope.value,
            order:order.value === "new" ? "" : order.value, page:page > 1 ? page : ""})) {
            if (value) url.searchParams.set(key, value);
        }
        try { history.replaceState(null, "", url); } catch { /* Some file viewers disable history. */ }
    }
}
function restore() {
    const query = new URLSearchParams(location.search);
    q.value = query.get("q") || "";
    for (const input of [topic, scope, order]) {
        input.value = query.get(input.name || input.id) || "";
        if (input.selectedIndex < 0) input.selectedIndex = 0;
    }
    page = parseInt(query.get("page"), 10) || 1;
    render(false);
    const target = document.getElementById(location.hash.slice(1));
    if (target && list.contains(target)) {
        target.scrollIntoView({block: "start"});
    }
}
function filter() {page = 1; render();}
function step(delta) {
    page += delta;
    render();
    document.querySelector(".results-bar").scrollIntoView({block:"start"});
    document.querySelector("#count").focus({preventScroll:true});
}
form.onsubmit = event => {event.preventDefault(); filter();};
form.oninput = order.onchange = filter;
form.onreset = event => {
    event.preventDefault();
    q.value = scope.value = topic.value = "";
    order.value = "new";
    filter();
    q.focus();
};
prev.onclick = () => step(-1);
next.onclick = () => step(1);
window.addEventListener("popstate", restore);
restore();
document.querySelector("#count").tabIndex = -1;
document.querySelector(".results-bar").hidden = form.hidden = false;
