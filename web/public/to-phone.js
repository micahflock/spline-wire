// splinelink.com opened on a phone: on to the phone page (/phone/), before this one is drawn (a plain script in the
// <head> of index.html, served as it is). A phone is a small screen worked by touch; a tablet keeps the computer's
// page, as does the Fusion add-in (?fusion). The rest of the address goes along (?relay=, #…).
(function () {
  if (/[?&]fusion\b/.test(location.search)) return;
  if (!matchMedia("(pointer: coarse)").matches || Math.min(screen.width, screen.height) >= 600) return;
  location.replace("phone/" + location.search + location.hash);
})();
