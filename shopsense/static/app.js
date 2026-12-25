const SVG = new Set(["svg", "g", "line", "rect", "circle", "text", "title"]);

/** Build an element. Text always goes in as text, never as HTML. */
function h(tag, props = {}, ...children) {
  const el = SVG.has(tag) ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) el.addEventListener(key.slice(2), value);
    else if (key === "style") Object.assign(el.style, value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

const number = new Intl.NumberFormat("en");
const pct = (v, digits = 1) => `${(v * 100).toFixed(digits)}%`;
const points = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)} points`;
const money = (v, digits = 2) =>
  `${v < 0 ? "−" : ""}$${Math.abs(v).toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
const signed = (v) => (v > 0 ? "+" : "") + money(v);

async function get(path) {
  const response = await fetch(`/api/${path}`);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Something went wrong");
  return data;
}

const figures = (items) => h("div", { class: "figures" },
  items.map(([value, label, tone]) => h("div", {}, h("strong", { class: tone }, value), h("span", {}, label))));

const table = (heads, body) => h("div", { class: "scroll" }, h("table", {},
  h("thead", {}, h("tr", {}, heads.map((t) => h("th", { scope: "col" }, t)))),
  h("tbody", {}, body.map((cells) => h("tr", {}, cells.map((c) => h("td", {}, c)))))));

const bars = (items) => h("ul", { class: "bars" }, items.map(([label, value, main]) =>
  h("li", { class: main ? "main" : null }, h("span", {}, label), h("span", {}, pct(value)),
    h("div", { class: "track" }, h("div", { class: "fill", style: { width: pct(value) } })))));

// --- discount test ------------------------------------------------------------

/** Dots with intervals around zero. A ring marks the truth the test cannot see. */
function effectPlot(rows) {
  const width = 560, left = 130, right = 14, step = 46;
  const values = rows.flatMap((r) => [...r.interval, r.truth, 0]);
  const pad = (Math.max(...values) - Math.min(...values)) * 0.06 || 1;
  const low = Math.min(...values) - pad, high = Math.max(...values) + pad;
  const x = (v) => left + ((v - low) / (high - low)) * (width - left - right);
  const height = rows.length * step + 26;
  const gap = [0.25, 0.5, 1, 2, 5, 10, 20].find((s) => (high - low) / s <= 7) ?? 50;
  const ticks = [];
  for (let t = Math.ceil(low / gap) * gap; t <= high; t += gap) ticks.push(t);
  return h("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Profit effect per person with confidence intervals. The table below has the values." },
    ticks.map((t) => [
      h("line", { class: Math.abs(t) < 1e-9 ? "zero" : "grid", x1: x(t), x2: x(t), y1: 0, y2: height - 24 }),
      h("text", { x: x(t), y: height - 6, "text-anchor": "middle" }, money(t, gap < 1 ? 2 : 0))]),
    rows.map((r, i) => {
      const y = i * step + step / 2;
      return h("g", {},
        h("title", {}, `${r.name}: measured ${signed(r.value)}, truth ${signed(r.truth)}`),
        h("text", { class: "label", x: 0, y: y + 4 }, r.name),
        h("line", { class: "range", x1: x(r.interval[0]), x2: x(r.interval[1]), y1: y, y2: y }),
        h("circle", { class: "dot", cx: x(r.value), cy: y, r: 6 }),
        h("circle", { class: "truth", cx: x(r.truth), cy: y, r: 9 }));
    }));
}

function discountResult(e) {
  const rows = [{ name: "Everyone", ...e.profit, truth: e.truth.profit },
    ...Object.entries(e.segments).map(([name, s]) => ({ name, ...s.profit, truth: s.truth }))];
  const all = e.profit.interval;
  const send = e.send_to.length === 2 ? "Send it to both groups"
    : e.send_to.length ? `Send it only to: ${e.send_to[0].toLowerCase()}` : "Do not send it";
  const why = all[1] < 0 ? "The offer loses money overall, even if it sells more."
    : all[0] > 0 ? "The offer makes money overall." : "This test cannot tell whether the offer makes or loses money overall.";
  return [
    figures([
      [points(e.sales.value), "change in people who bought"],
      [signed(e.profit.value), "change in profit per person", all[0] > 0 ? "good" : all[1] < 0 ? "bad" : ""],
      [send, "what the test recommends"],
    ]),
    h("div", { class: "split" },
      h("figure", {}, effectPlot(rows),
        h("figcaption", {}, "Change in profit per person. Dot: measured by the test, with its likely range. Ring: the true effect, known only because the shop is simulated.")),
      h("div", {}, h("p", {}, why),
        table(["Group", "People", "Measured", "Truth"], rows.map((r) =>
          [r.name, number.format(e.segments[r.name]?.people ?? e.people), signed(r.value), signed(r.truth)])),
        h("p", { class: "muted" }, "Profit per 1,000 people: ", Object.entries(e.policy_per_1000).map(([k, v]) => `${k.toLowerCase()} ${money(v, 0)}`).join(", "), "."))),
  ];
}

function discountSection(first, trust) {
  const result = h("div", { style: { display: "grid", gap: "1.4rem" }, "aria-live": "polite" }, discountResult(first));
  const output = h("output", {}, pct(first.discount, 0));
  let turn = 0, timer;
  const slider = h("input", { type: "range", id: "size", min: 5, max: 40, step: 5, value: first.discount * 100,
    oninput: () => {
      output.textContent = `${slider.value}%`;
      clearTimeout(timer);
      const mine = ++turn;
      timer = setTimeout(async () => {
        try {
          const next = await get(`experiment?discount=${slider.value / 100}`);
          if (mine === turn) result.replaceChildren(...discountResult(next));
        } catch (error) {
          if (mine === turn) result.replaceChildren(h("p", { class: "bad" }, error.message));
        }
      }, 150);
    } });
  return h("section", { id: "discount" },
    h("h2", {}, "Should we send a discount to people who leave a full cart?"),
    h("p", { class: "lead" }, "Half of the people who abandoned a cart get an offer and half do not. More sales is not enough: some buyers would have paid full price, so the test is judged on profit."),
    h("div", { class: "control" }, h("label", { for: "size" }, "Discount"), slider, output),
    result,
    h("p", { class: "muted" }, `Repeating the test ${number.format(trust.rounds)} times: ${pct(trust.false_alarms)} raised a false alarm when there was no effect (5% expected), and ${pct(trust.coverage)} of the 95% ranges held the true value.`));
}

// --- churn --------------------------------------------------------------------

function churnSection(c, showCustomer) {
  return h("section", { id: "churn" },
    h("h2", {}, "Which customers are about to stop buying?"),
    h("p", { class: "lead" }, `For ${number.format(c.customers)} active customers, the model predicts who will not order in the next 60 days. It was tested on a later period than it learned from.`),
    figures([
      [c.auc.toFixed(3), `AUC, against ${c.baseline_auc.toFixed(3)} for days since last order`],
      [pct(c.top_tenth_churned, 0), "of the riskiest tenth did stop"],
      [pct(c.churn_rate, 0), "of all active customers stopped"],
    ]),
    h("div", { class: "split" },
      h("div", {}, h("h3", {}, "Contact these customers first"),
        h("p", { class: "muted" }, "Ranked by risk multiplied by past spending."),
        table(["Customer", "Risk", "Last visit", "Spent"], c.at_risk.slice(0, 8).map((p) => [
          h("button", { class: "link", onclick: () => showCustomer(p.customer_id) }, `#${p.customer_id}`),
          pct(p.risk, 0), `${Math.round(p.days_since_visit)} days ago`, money(p.revenue, 0)]))),
      h("div", {}, h("h3", {}, "Can the risk numbers be trusted?"),
        h("p", { class: "muted" }, "Customers in ten groups, from lowest to highest risk. The two numbers should be close."),
        table(["Group", "Predicted", "Really stopped"], c.calibration.map((g, i) => [i + 1, pct(g.predicted, 0), pct(g.actual, 0)])))));
}

// --- recommendations ----------------------------------------------------------

function recommendSection(r) {
  const input = h("input", { type: "number", id: "who", min: 0, required: true, value: 42 });
  const box = h("div", { style: { display: "grid", gap: "1rem" }, "aria-live": "polite" });
  let turn = 0;
  async function show(id) {
    input.value = id;
    const mine = ++turn;
    let content;
    try {
      const c = await get(`customers/${id}`);
      content = [
        h("p", {}, `Customer #${c.customer_id} from ${c.country} joined on ${c.signup_date}. `,
          c.orders.length ? `Latest orders: ${c.orders.slice(0, 4).map((o) => o.name).join(", ")}.` : "No orders yet."),
        c.recommendations.length ? h("ul", { class: "recs" }, c.recommendations.map((p) => h("li", {},
          h("h3", {}, p.name), h("p", {}, money(p.price)), h("p", { class: "muted" }, `Because of ${p.because}`))))
          : h("p", { class: "muted" }, "This customer has not looked at anything yet, so there is nothing to go on."),
      ];
    } catch (error) {
      content = [h("p", { class: "bad" }, error.message)];
    }
    if (mine === turn) box.replaceChildren(...content);
  }
  show(input.value);
  const section = h("section", { id: "recommend" },
    h("h2", {}, "What should each customer see next?"),
    h("p", { class: "lead" }, `Tested on ${number.format(r.customers)} customers: how often did ten suggestions, out of ${r.products} products, include something they bought for the first time in the next 60 days?`),
    h("div", { class: "split" },
      h("div", {}, bars(Object.entries(r.methods).map(([name, m]) => [name, m.hit_rate, name === "Similar shoppers"]))),
      h("p", { class: "muted" }, `"Similar shoppers" leads the best simple method by ${points(r.lead.value).slice(1)} (95% range ${points(r.lead.interval[0]).slice(1, -7)} to ${points(r.lead.interval[1]).slice(1)}). Simulated customers have steadier tastes than real ones, so expect a smaller lead in practice.`)),
    h("form", { class: "control", onsubmit: (event) => { event.preventDefault(); show(input.value); } },
      h("label", { for: "who" }, "Customer number"), input, h("button", {}, "Show suggestions")),
    box);
  return { section, show: (id) => { show(id); section.scrollIntoView(); } };
}

// --- shop ---------------------------------------------------------------------

function revenueChart(months) {
  const width = 560, height = 220, left = 52, bottom = 24;
  const most = Math.max(...months.map((m) => m.revenue));
  const unit = 10 ** Math.floor(Math.log10(most));
  const top = [1, 1.5, 2, 3, 4, 5, 6, 8, 10].find((n) => n * unit >= most) * unit;
  const slot = (width - left) / months.length;
  const y = (v) => 8 + (1 - v / top) * (height - bottom - 8);
  const name = (m) => new Date(`${m.month}T00:00`).toLocaleDateString("en", { month: "short", year: "numeric" });
  const readout = h("p", { class: "readout" }, "Point at a month for its numbers.");
  const show = (m) => () => (readout.textContent = `${name(m)}: ${money(m.revenue, 0)} from ${number.format(m.orders)} orders`);
  return h("figure", {}, h("svg", { viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "Revenue by month" },
    [0, top / 2, top].map((v) => [h("line", { class: "grid", x1: left, x2: width, y1: y(v), y2: y(v) }),
      h("text", { x: left - 8, y: y(v) + 4, "text-anchor": "end" }, `$${number.format(v / 1000)}k`)]),
    months.map((m, i) => [
      h("rect", { class: "hit", x: left + i * slot, y: 0, width: slot, height: height - bottom, tabindex: 0, role: "img",
        "aria-label": `${name(m)}: ${money(m.revenue, 0)}`, onpointerenter: show(m), onfocus: show(m) }),
      h("rect", { class: "column", x: left + i * slot + 2, y: y(m.revenue), width: slot - 4, height: y(0) - y(m.revenue), rx: 3, "pointer-events": "none" }),
      i % 3 === 0 && h("text", { x: left + i * slot + 2, y: height - 6 }, name(m))])), readout);
}

function cohortTable(cells) {
  const groups = Map.groupBy(cells, (c) => c.cohort);
  const longest = Math.max(...cells.map((c) => c.month_number));
  const most = Math.max(...cells.map((c) => c.share));
  return h("div", { class: "scroll" }, h("table", { class: "cohorts" },
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "First order"), h("th", { scope: "col" }, "People"),
      Array.from({ length: longest }, (_, i) => h("th", { scope: "col" }, `+${i + 1}`)))),
    h("tbody", {}, [...groups].map(([cohort, row]) => h("tr", {},
      h("th", { scope: "row" }, `Q${Math.floor((Number(cohort.slice(5, 7)) - 1) / 3) + 1} ${cohort.slice(0, 4)}`),
      h("td", {}, number.format(row[0].size)),
      row.map((c) => {
        const strength = Math.round((c.share / most) * 100);
        return h("td", { style: { background: `color-mix(in oklab, #7a3a69 ${strength}%, #f6eef3)`, color: strength > 70 ? "#fff" : "#2a1a26" } }, pct(c.share, 0));
      }))))));
}

function shopSection(shop, quality) {
  const f = shop.funnel;
  const dropped = quality.raw_rows - quality.clean_rows;
  return h("section", { id: "shop" },
    h("h2", {}, "How is the shop doing?"),
    h("div", { class: "split" },
      h("div", {}, h("h3", {}, "Revenue by month"), revenueChart(shop.monthly)),
      h("div", {}, h("h3", {}, "From visit to order"),
        bars([["Visits", 1], ["Added to cart", f.carts / f.visits], ["Ordered", f.orders / f.visits, true]]),
        h("p", { class: "muted" }, `${number.format(f.visits)} visits and ${number.format(f.orders)} orders.`))),
    h("div", {}, h("h3", {}, "Do customers come back?"),
      h("p", { class: "muted" }, "Share of each group who ordered again, by 30-day months after their first order."),
      cohortTable(shop.cohorts)),
    h("p", { class: "muted" }, `Data check: ${number.format(dropped)} of ${number.format(quality.raw_rows)} log rows were removed as repeated, missing a product or badly priced.`));
}

try {
  const [results, shop] = await Promise.all([get("results"), get("shop")]);
  const recommend = recommendSection(results.recommendations);
  document.getElementById("main").replaceChildren(
    discountSection(results.experiment, results.experiment_trust),
    churnSection(results.churn, recommend.show),
    recommend.section,
    shopSection(shop, results.quality));
} catch (error) {
  document.getElementById("main").replaceChildren(h("p", { class: "bad" }, `The dashboard could not load. ${error.message}`));
}
