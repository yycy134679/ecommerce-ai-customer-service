(() => {
  "use strict";

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function percent(value, digits = 1) {
    return value == null ? "—" : `${(value * 100).toFixed(digits)}%`;
  }

  window.MewHelpCommon = Object.freeze({ element, percent });
})();
