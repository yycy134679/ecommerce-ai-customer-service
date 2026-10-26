(() => {
  const entries=[['/admin','工作台概览'],['/','售后对话'],['/kb','知识库'],['/review','缺口审核'],['/observability','观测与成本'],['/rag-eval','评估报告']];
  const nav=document.querySelector('.main-nav');
  if(!nav)return;
  nav.replaceChildren();
  for(const [url,label]of entries){const a=document.createElement('a');a.href=url;a.textContent=label;if(location.pathname===url)a.setAttribute('aria-current','page');nav.append(a);}
})();
