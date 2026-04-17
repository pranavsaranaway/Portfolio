const carousel = document.getElementById("carousel");

function cardScrollWidth() {
  const card = carousel.querySelector(".project-card");
  return card ? card.offsetWidth + 20 : 340; // card width + gap
}

document.querySelector(".carousel-btn.left").addEventListener("click", () => {
  carousel.scrollBy({ left: -cardScrollWidth(), behavior: "smooth" });
});

document.querySelector(".carousel-btn.right").addEventListener("click", () => {
  carousel.scrollBy({ left: cardScrollWidth(), behavior: "smooth" });
});
