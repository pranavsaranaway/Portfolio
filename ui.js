const carousel = document.getElementById("carousel");
const originals = Array.from(carousel.querySelectorAll(".project-card"));
const count = originals.length;

// Clone the full set of cards before and after the originals so there is
// always content on both sides: [clones][originals][clones]
originals.forEach((card) => {
  const clone = card.cloneNode(true);
  clone.setAttribute("aria-hidden", "true");
  carousel.appendChild(clone);
});
originals
  .slice()
  .reverse()
  .forEach((card) => {
    const clone = card.cloneNode(true);
    clone.setAttribute("aria-hidden", "true");
    carousel.insertBefore(clone, carousel.firstChild);
  });

function cardScrollWidth() {
  const card = carousel.querySelector(".project-card");
  return card ? card.offsetWidth + 20 : 340; // card width + gap
}

function setWidth() {
  return cardScrollWidth() * count;
}

// Jump instantly (no smooth animation) to keep the jump invisible
function jumpTo(left) {
  carousel.scrollTo({ left, behavior: "instant" });
}

// Start on the first original card
jumpTo(setWidth());

// Once scrolling stops inside a cloned set, silently jump back to the
// matching spot in the original set
function recenter() {
  const w = setWidth();
  if (carousel.scrollLeft < w) {
    jumpTo(carousel.scrollLeft + w);
  } else if (carousel.scrollLeft >= w * 2) {
    jumpTo(carousel.scrollLeft - w);
  }
}

if ("onscrollend" in window) {
  carousel.addEventListener("scrollend", recenter);
} else {
  let timer;
  carousel.addEventListener("scroll", () => {
    clearTimeout(timer);
    timer = setTimeout(recenter, 150);
  });
}

window.addEventListener("resize", () => {
  // Keep the same card in view after the card width changes
  const index = Math.round(carousel.scrollLeft / cardScrollWidth()) % count;
  jumpTo(setWidth() + index * cardScrollWidth());
});

document.querySelector(".carousel-btn.left").addEventListener("click", () => {
  carousel.scrollBy({ left: -cardScrollWidth(), behavior: "smooth" });
});

document.querySelector(".carousel-btn.right").addEventListener("click", () => {
  carousel.scrollBy({ left: cardScrollWidth(), behavior: "smooth" });
});

// Publication TL;DR toggles
document.querySelectorAll(".pub-tldr-btn").forEach((btn) => {
  const panel = document.getElementById(btn.getAttribute("aria-controls"));
  btn.addEventListener("click", () => {
    const open = btn.getAttribute("aria-expanded") === "true";
    btn.setAttribute("aria-expanded", String(!open));
    panel.hidden = open;
  });
});
