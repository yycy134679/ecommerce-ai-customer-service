// 三页共用：手机宽度下的导航菜单开关。
(() => {
  const frame = document.querySelector(".frame");
  const toggle = document.querySelector(".menu-toggle");
  const scrim = document.querySelector(".nav-scrim");
  const rail = document.querySelector(".nav-rail");
  if (!frame || !toggle || !rail) return;

  const setOpen = (open) => {
    frame.classList.toggle("nav-open", open);
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-label", open ? "关闭菜单" : "打开菜单");
    if (open) rail.querySelector("a, button")?.focus();
  };

  toggle.addEventListener("click", () => setOpen(!frame.classList.contains("nav-open")));
  scrim?.addEventListener("click", () => setOpen(false));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && frame.classList.contains("nav-open")) {
      setOpen(false);
      toggle.focus();
    }
  });
  // 点导航里的按钮或链接后收起菜单，避免遮住结果。
  rail.addEventListener("click", (event) => {
    if (event.target.closest("a, button")) setOpen(false);
  });
  window.matchMedia("(min-width: 780px)").addEventListener("change", (event) => {
    if (event.matches) setOpen(false);
  });
})();
