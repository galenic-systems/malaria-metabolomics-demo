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
  chart.setOption({
    xAxis: { type: "value" },
    yAxis: { type: "category", data: data.map(d => d.metabolite) },
    series: [{
      type: "bar",
      data: data.map(d => ({
        value: d.mean_abs_shap,
        itemStyle: { color: d.mean_shap >= 0 ? "#c0392b" : "#1f77b4" }
      }))
    }],
    grid: { left: 220, right: 20, top: 20, bottom: 20 }
  });
}
