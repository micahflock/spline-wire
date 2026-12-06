// The small pages with no code of their own (/start/, /privacy/): only the footer's build line.

document.getElementById("build")!.textContent = `splinewire ${import.meta.env.APP_VERSION} · build ${import.meta.env.BUILD_ID}`;
