"use strict";

function setupCatalog() {
  const topics = document.querySelector(".topics");
  const search = document.querySelector(".search");
  const input = search.querySelector("input");
  const count = document.querySelector("#count");
  const empty = document.querySelector("#empty");
  const filters = [
    ["全部笔记", "", "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z"],
    ["训练与调度", "rollout-scheduling policy-lag truncation-reward session-drain group-versions hot-swap", "M3 6h12m4 0h2M3 12h4m4 0h10M3 18h10m4 0h4M15 4v4h4V4zM7 10v4h4v-4zM13 16v4h4v-4z"],
    ["CPU 实验", "cpu-scheduling cpu-worker-sweep cpu-sync-latency cpu-sync-overlap cpu-weight-stages cpu-rollout-pipeline exclusive-pipeline shared-rate shared-dependencies trainer-resource swap-timeline decision-burst early-admission kv-load-recheck kv-recompute batch-window batch-refill zero-advantage double-refill", "M9 3h6m-5 0v7L4 20q0 1 1 1h14q1 0 1-1l-6-10V3M8 14h8"],
    ["权重同步", "weight-sync weight-transport pull-failure weight-read-deadline batched-weight-read delta-pull-plan gpu-fetch-chunks cpu-prefetch-storage prefetch-drain close-retry policy-version-load", "M3 7h18l-4-4M21 17H3l4 4"],
    ["显存与并行", "flux-parallelism activation-offload offload-prefetch kv-page-rule native-generator-cap", "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3"],
    ["测量与复现", "throughput run-records checkpoint-retention async-metrics native-cap-plan", "M3 3v18h18M8 16v-4m5 4V6m5 10V9"]
  ];
  const rows = Array.from(document.querySelectorAll(".catalog tbody tr"), row => {
    const link = row.querySelector("a");
    const slug = link.pathname.split("/").pop().replace(/\.(md|html)$/, "");
    const topic = filters.findIndex(([, list]) => list.split(" ").includes(slug));
    return { row, topic, text: (row.textContent + " " + slug).toLowerCase() };
  });
  if (!rows.length) return;
  let selected = 0;
  const buttons = filters.map(([name, , path], index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' + path + '"/></svg>';
    button.append(name, document.createElement("span"));
    button.onclick = () => {
      const notes = document.querySelector("#notes");
      const scrolled = notes.getBoundingClientRect().top < 0;
      selected = index;
      update();
      if (scrolled) notes.scrollIntoView();
    };
    topics.append(button);
    return button;
  });
  function update() {
    const terms = input.value.trim().toLowerCase().split(/\s+/);
    const totals = filters.map(() => 0);
    for (const { row, topic, text } of rows) {
      const match = terms.every(term => text.includes(term));
      if (match) {
        totals[0]++;
        if (topic > 0) totals[topic]++;
      }
      row.hidden = !match || (selected !== 0 && selected !== topic);
    }
    buttons.forEach((button, index) => {
      button.setAttribute("aria-pressed", String(index === selected));
      button.lastElementChild.textContent = totals[index];
    });
    count.textContent = totals[selected] + " 篇";
    empty.hidden = totals[selected] > 0;
  }
  input.addEventListener("input", update);
  empty.querySelector("button").onclick = () => {
    selected = 0;
    input.value = "";
    update();
    input.focus();
  };
  topics.hidden = search.hidden = false;
  update();
}

function setupOutline() {
  const aside = document.querySelector("aside");
  const headings = [...document.querySelectorAll("article h2[id]")];
  if (headings.length < 2) return;
  const panel = aside.querySelector("details");
  const compact = matchMedia("(max-width: 960px)");
  panel.open = !compact.matches;
  compact.addEventListener("change", () => { panel.open = !compact.matches; });
  const links = headings.map(heading => {
    const link = document.createElement("a");
    link.textContent = heading.textContent;
    link.href = "#" + encodeURIComponent(heading.id);
    aside.querySelector("nav").append(link);
    return link;
  });
  aside.hidden = false;
  function highlight() {
    let active = -1;
    headings.forEach((section, i) => {
      if (section.getBoundingClientRect().top < 135) active = i;
    });
    links.forEach((link, i) => {
      if (i === active) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    });
  }
  window.addEventListener("scroll", highlight, { passive: true });
  highlight();
}

function setupSakura() {
  const cover = document.querySelector(".cover");
  const flowers = cover.querySelector(".blossoms");
  const toggle = cover.querySelector(".petal-toggle");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let paused = motion.matches;
  try { paused ||= localStorage.getItem("sakura-paused") === "true"; } catch {}
  const random = (min, max) => min + Math.random() * (max - min);
  const count = 20;
  for (let i = 0; i < count; i++) {
    const leaf = document.createElement("i");
    // Stagger the phases so the scene is already in motion at first paint.
    const duration = random(15, 26);
    leaf.style.left = random(-2, 117) + "%";
    leaf.style.width = random(6, 14) + "px";
    leaf.style.opacity = random(.26, .60);
    leaf.style.animationDuration = duration + "s";
    leaf.style.animationDelay = -duration * (i + Math.random()) / count + "s";
    leaf.style.setProperty("--sway", random(16, 62) + "px");
    leaf.style.setProperty("--turn", random(180, 470) + "deg");
    flowers.append(leaf);
  }
  function update() {
    cover.classList.toggle("paused", paused);
    toggle.title = paused ? "开启落樱" : "暂停落樱";
    toggle.setAttribute("aria-label", toggle.title);
  }
  toggle.onclick = () => {
    paused = !paused;
    try { localStorage.setItem("sakura-paused", String(paused)); } catch {}
    update();
  };
  motion.addEventListener("change", event => {
    if (event.matches) {
      paused = true;
      update();
    }
  });
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(([entry]) => {
      cover.classList.toggle("offscreen", !entry.isIntersecting);
    });
    observer.observe(cover);
  }
  update();
  toggle.hidden = false;
}

if (document.querySelector(".catalog")) {
  const header = document.querySelector("header");
  function updateHeader() {
    header.classList.toggle("at-top", window.scrollY < 12);
  }
  updateHeader();
  window.addEventListener("scroll", updateHeader, { passive: true });
  setupCatalog();
  setupSakura();
} else {
  setupOutline();
}
