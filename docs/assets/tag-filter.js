// Qamomile docs tag filter.
//
// Turns the generated tags landing page (docs/<lang>/tags/index.md, see
// docs/scripts/build_doc_tags.py) into a client-side multi-tag filter:
// clicking tag chips selects them, and the article cards below show only
// the articles that carry all (or any) of the selected tags.
//
// State lives in the URL query and nowhere else:
//   ?tags=a,b        selected tags (sorted, known tags only)
//   &match=any       "any tag" mode; absent means "all tags"
// One idempotent render() derives every piece of presentation from that
// state, so it is safe to call any number of times.
//
// The script only sets classes and attributes on elements the page
// already contains. It never creates, removes, or rewrites nodes or text.
// mystmd is a React SPA and its hydration recovery replaces the body
// after first paint (see lightbox.js); a render that only touches
// classes and attributes converges after that recovery, and it cannot
// cause a React text-mismatch. For the same reason the visible count is
// the `data-count` attribute shown through CSS, and all copy stays in
// the Python renderer, so this file holds no locale strings.
//
// Every tag chip site-wide links to `/tags?tags=<tag>`, and this script reads
// that query on load. Without JavaScript the controls stay hidden (CSS) and
// the filter page shows every card, so a chip click does not narrow the list.
(function () {
  "use strict";

  var RESULTS = ".qamomile-tag-filter-results";
  var HIDDEN = "qamomile-tag-filter-hidden";

  function text(el) {
    return (el.textContent || "").trim();
  }

  function each(list, fn) {
    Array.prototype.forEach.call(list, fn);
  }

  function resultsGrid() {
    return document.querySelector(RESULTS);
  }

  // Everything except the grid lookup is scoped to the grid's parent.
  function pageScope(grid) {
    return grid.parentElement;
  }

  function knownTags(scope) {
    var chips = scope.querySelectorAll(
      ".qamomile-tag-filter-chips a.tag-chip"
    );
    return Array.prototype.map.call(chips, text);
  }

  // readState: URL query string + known tag names -> {tags, match}.
  // Unknown and duplicate tags are dropped and the rest sorted, so every
  // selection has exactly one URL spelling.
  function readState(search, known) {
    var params = new URLSearchParams(search);
    var tags = (params.get("tags") || "")
      .split(",")
      .filter(function (tag, i, all) {
        return known.indexOf(tag) >= 0 && all.indexOf(tag) === i;
      })
      .sort();
    return { tags: tags, match: params.get("match") === "any" ? "any" : "all" };
  }

  // writeState: replaces the current history entry's URL, keeping
  // unrelated query params and the hash. Commas are written unescaped.
  function writeState(state) {
    var params = new URLSearchParams(window.location.search);
    params.delete("tags");
    params.delete("match");
    var rest = params.toString();
    var own = [];
    if (state.tags.length) {
      own.push("tags=" + state.tags.map(encodeURIComponent).join(","));
    }
    if (state.match === "any") {
      own.push("match=any");
    }
    var query = own.concat(rest ? [rest] : []).join("&");
    window.history.replaceState(
      window.history.state,
      "",
      window.location.pathname +
        (query ? "?" + query : "") +
        window.location.hash
    );
  }

  // matches: an empty selection matches everything.
  function matches(cardTags, state) {
    if (!state.tags.length) {
      return true;
    }
    var has = function (tag) {
      return cardTags.indexOf(tag) >= 0;
    };
    return state.match === "any" ? state.tags.some(has) : state.tags.every(has);
  }

  function setAttr(el, name, value) {
    if (el.getAttribute(name) !== value) {
      el.setAttribute(name, value);
    }
  }

  function setClass(el, name, on) {
    if (el.classList.contains(name) !== on) {
      el.classList.toggle(name, on);
    }
  }

  function currentState(scope) {
    return readState(window.location.search, knownTags(scope));
  }

  function render() {
    var grid = resultsGrid();
    if (!grid) {
      return;
    }
    var scope = pageScope(grid);
    var state = currentState(scope);
    var visible = 0;

    each(grid.querySelectorAll(".myst-card"), function (card) {
      var tags = Array.prototype.map.call(
        card.querySelectorAll("a.tag-chip"),
        text
      );
      var show = matches(tags, state);
      if (show) {
        visible += 1;
      }
      setClass(card, HIDDEN, !show);
    });

    each(scope.querySelectorAll("a.tag-chip"), function (chip) {
      setAttr(chip, "role", "button");
      setAttr(
        chip,
        "aria-pressed",
        state.tags.indexOf(text(chip)) >= 0 ? "true" : "false"
      );
    });

    [
      [".qamomile-tag-filter-match-all", "all"],
      [".qamomile-tag-filter-match-any", "any"],
    ].forEach(function (pair) {
      var link = scope.querySelector(pair[0]);
      if (link) {
        setAttr(link, "role", "button");
        setAttr(link, "aria-pressed", state.match === pair[1] ? "true" : "false");
      }
    });

    // Clear is a one-shot action, so it is a button without a pressed state.
    var clear = scope.querySelector(".qamomile-tag-filter-clear");
    if (clear) {
      setAttr(clear, "role", "button");
    }

    each(scope.querySelectorAll(".qamomile-tag-filter-count"), function (el) {
      setAttr(el, "data-count", String(visible));
    });

    var controls = scope.querySelector(".qamomile-tag-filter-controls");
    if (controls) {
      setClass(controls, "qamomile-tag-filter-ready", true);
    }

    var empty = scope.querySelector(".qamomile-tag-filter-empty");
    if (empty) {
      setClass(empty, "qamomile-tag-filter-empty-visible", visible === 0);
    }
  }

  // keepInPlace: scroll so `el` sits at viewport offset `top` again.
  // Hiding cards above a clicked chip shortens the page; a browser
  // without scroll anchoring (Safari) would otherwise leave the chip
  // off screen. Where the browser already anchored, the shift is zero.
  function keepInPlace(el, top) {
    if (!el.getClientRects().length) {
      return;
    }
    var shift = el.getBoundingClientRect().top - top;
    if (shift) {
      window.scrollBy({ top: shift, behavior: "instant" });
    }
  }

  // controlKind: which filter control the link `a` is, or null.
  function controlKind(a) {
    var classes = a.classList;
    if (classes.contains("tag-chip")) {
      return "tag";
    }
    if (classes.contains("qamomile-tag-filter-match-all")) {
      return "all";
    }
    if (classes.contains("qamomile-tag-filter-match-any")) {
      return "any";
    }
    if (classes.contains("qamomile-tag-filter-clear")) {
      return "clear";
    }
    return null;
  }

  // act: apply the click (or Space key) on link `a`; true when handled.
  function act(a, scope) {
    var kind = controlKind(a);
    if (!kind) {
      return false;
    }
    var state = currentState(scope);
    var top = a.getBoundingClientRect().top;
    if (kind === "tag") {
      var tag = text(a);
      var index = state.tags.indexOf(tag);
      if (index >= 0) {
        state.tags.splice(index, 1);
      } else {
        state.tags.push(tag);
        state.tags.sort();
      }
    } else if (kind === "clear") {
      state.tags = [];
    } else {
      state.match = kind;
    }
    writeState(state);
    render();
    keepInPlace(a, top);
    return true;
  }

  function targetLink(event, scope) {
    if (!event.target || !event.target.closest) {
      return null;
    }
    var a = event.target.closest("a");
    return a && scope.contains(a) ? a : null;
  }

  // Capture phase on window so the handler runs before the SPA router
  // sees the click on the chip's href.
  window.addEventListener(
    "click",
    function (event) {
      if (
        event.defaultPrevented ||
        event.button !== 0 ||
        event.metaKey ||
        event.ctrlKey ||
        event.shiftKey ||
        event.altKey
      ) {
        // Modifier clicks follow the href: the filter page for that tag,
        // in a new tab.
        return;
      }
      var grid = resultsGrid();
      if (!grid) {
        return;
      }
      var scope = pageScope(grid);
      var a = targetLink(event, scope);
      if (a && act(a, scope)) {
        event.preventDefault();
        event.stopPropagation();
      }
    },
    true
  );

  window.addEventListener(
    "keydown",
    function (event) {
      if (event.key !== " " || event.defaultPrevented) {
        return;
      }
      var grid = resultsGrid();
      if (!grid) {
        return;
      }
      var scope = pageScope(grid);
      var a = targetLink(event, scope);
      if (!a || !controlKind(a)) {
        return;
      }
      // A held key repeats keydown; act once per press, and swallow the
      // repeats so they neither toggle again nor scroll the page.
      if (!event.repeat) {
        act(a, scope);
      }
      event.preventDefault();
      event.stopPropagation();
    },
    true
  );

  function init() {
    render();
    // render() writes only when a value differs, so observing our own
    // attribute writes is not needed (childList + subtree only) and the
    // callback settles after one pass. It runs straight from the
    // observer: requestAnimationFrame never fires in a hidden tab.
    new MutationObserver(render).observe(document.documentElement, {
      childList: true,
      subtree: true,
    });
    window.addEventListener("popstate", render);
    window.addEventListener("pageshow", render);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
