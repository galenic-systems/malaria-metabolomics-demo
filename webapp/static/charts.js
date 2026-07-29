function renderShapChart(el, data) {
  const chart = echarts.init(el);
  chart.setOption({
    xAxis: { type: "value" },
    yAxis: { type: "category", data: data.map(d => d.metabolite) },
    series: [{
      type: "bar",
      data: data.map(d => ({
        value: d.shap_value,
        itemStyle: { color: d.shap_value >= 0 ? "#c0392b" : "#1f77b4" }
      }))
    }],
    grid: { left: 200, right: 20, top: 20, bottom: 20 }
  });
}

function renderGlobalChart(el, data) {
  const chart = echarts.init(el);
  // Support both SHAP mode (mean_abs_shap / mean_shap) and proxy mode
  // (mean_abs_proxy / mean_proxy) — pick whichever key is present.
  const absKey = data[0] && "mean_abs_shap" in data[0] ? "mean_abs_shap" : "mean_abs_proxy";
  const signKey = data[0] && "mean_shap" in data[0] ? "mean_shap" : "mean_proxy";
  chart.setOption({
    xAxis: { type: "value" },
    yAxis: { type: "category", data: data.map(d => d.metabolite) },
    series: [{
      type: "bar",
      data: data.map(d => ({
        value: d[absKey],
        itemStyle: { color: d[signKey] >= 0 ? "#c0392b" : "#1f77b4" }
      }))
    }],
    grid: { left: 220, right: 20, top: 20, bottom: 20 }
  });
}
