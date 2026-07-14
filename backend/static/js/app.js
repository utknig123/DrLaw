// ====================================
// LENIS
// ====================================

const lenis = new Lenis({

    duration: 1.2,

    smoothWheel: true
});

function raf(time) {

    lenis.raf(time);

    requestAnimationFrame(raf);
}

requestAnimationFrame(raf);


// ====================================
// GSAP
// ====================================

gsap.registerPlugin(ScrollTrigger);


// ====================================
// NAVBAR
// ====================================

gsap.from(".navbar", {

    y: -100,

    opacity: 0,

    duration: 1
});


// ====================================
// HERO
// ====================================

gsap.from(".hero h1", {

    y: 100,

    opacity: 0,

    duration: 1.4,

    ease: "power4.out"
});

gsap.from(".hero p", {

    y: 50,

    opacity: 0,

    delay: .4,

    duration: 1
});

gsap.from(".hero-buttons", {

    y: 50,

    opacity: 0,

    delay: .6,

    duration: 1
});

gsap.from(".orbital", {

    scale: .5,

    opacity: 0,

    duration: 2,

    ease: "elastic.out(1,.5)"
});


// ====================================
// MOUSE PARALLAX
// ====================================

document.addEventListener(
    "mousemove",

    e => {

        const x =
            (window.innerWidth / 2 - e.clientX) / 40;

        const y =
            (window.innerHeight / 2 - e.clientY) / 40;

        gsap.to(".orbital", {

            x,
            y,

            duration: 2
        });
    }
);


// ====================================
// REVEAL ANIMATIONS
// ====================================

gsap
    .utils
    .toArray(".reveal")
    .forEach(el => {

        gsap.from(el, {

            opacity: 0,

            y: 80,

            duration: 1,

            ease: "power3.out",

            scrollTrigger: {

                trigger: el,

                start: "top 85%"
            }
        });

    });


// ====================================
// STATS  (safe fade — never leaves cards hidden)
// ====================================

gsap.utils.toArray(".stat-card").forEach((card, i) => {
    gsap.fromTo(card,
        { opacity: 0, y: 40 },
        {
            opacity: 1,
            y: 0,
            duration: .9,
            delay: i * .12,
            ease: "power3.out",
            immediateRender: false,
            scrollTrigger: {
                trigger: card,
                start: "top 92%",
                once: true,
                toggleActions: "play none none none"
            },
            onComplete: () => gsap.set(card, { clearProps: "opacity,transform" })
        }
    );
});


// ====================================
// CARD GLOW
// ====================================

document
    .querySelectorAll(
        ".category,.work-card"
    )
    .forEach(card => {

        card.addEventListener(
            "mousemove",

            e => {

                const rect =
                    card.getBoundingClientRect();

                const x =
                    e.clientX - rect.left;

                const y =
                    e.clientY - rect.top;

                card.style.background =
                    `radial-gradient(
                        circle at ${x}px ${y}px,
                        rgba(255,77,157,.12),
                        rgba(255,255,255,.03)
                    )`;
            }
        );

        card.addEventListener(
            "mouseleave",

            () => {

                card.style.background =
                    "rgba(255,255,255,.03)";
            }
        );

    });


// ====================================
// KNOWLEDGE ORB — stationary (no rotation)
// ====================================
// Nodes remain fixed in the circle. Hover interactions are handled in CSS.
gsap.utils.toArray('.node').forEach((n, i) => {
    gsap.from(n, { opacity: 0, scale: 0.6, duration: 0.8, delay: i * 0.08, ease: 'power3.out',
        scrollTrigger: { trigger: '.legal-orb', start: 'top 80%', once: true } });
});


// ====================================
// TESTIMONIALS
// ====================================

gsap.to(".testimonial-slider", {

    x: -600,

    duration: 20,

    repeat: -1,

    ease: "none"
});


// ====================================
// BACKGROUND GLOWS
// ====================================

gsap.to(".glow1", {

    x: 200,

    y: 100,

    duration: 20,

    repeat: -1,

    yoyo: true
});

gsap.to(".glow2", {

    x: -200,

    y: -100,

    duration: 25,

    repeat: -1,

    yoyo: true
});


// ====================================
// BUTTON MAGNETIC
// ====================================

document
    .querySelectorAll("button")
    .forEach(button => {

        button.addEventListener(
            "mousemove",

            e => {

                const rect =
                    button.getBoundingClientRect();

                const x =
                    e.clientX -
                    (rect.left + rect.width / 2);

                const y =
                    e.clientY -
                    (rect.top + rect.height / 2);

                gsap.to(button, {

                    x: x * .2,

                    y: y * .2,

                    duration: .3
                });
            }
        );

        button.addEventListener(
            "mouseleave",

            () => {

                gsap.to(button, {

                    x: 0,

                    y: 0,

                    duration: .3
                });
            }
        );

    });


// ====================================
// CURSOR
// ====================================

const cursor =
    document.querySelector(".cursor");

if (cursor) {

    document.addEventListener(
        "mousemove",

        e => {

            gsap.to(cursor, {

                x: e.clientX,

                y: e.clientY,

                duration: .2
            });
        }
    );
}


// ====================================
// GLOW FOLLOWER
// ====================================

const glow =
    document.querySelector(
        ".mouse-glow"
    );

if (glow) {

    document.addEventListener(
        "mousemove",

        e => {

            gsap.to(glow, {

                x: e.clientX - 250,

                y: e.clientY - 250,

                duration: 1
            });
        }
    );
}


// ====================================
// SCROLL PROGRESS
// ====================================

window.addEventListener(
    "scroll",

    () => {

        const win =
            document.documentElement;

        const progress =
            win.scrollTop /
            (win.scrollHeight -
                win.clientHeight);

        const bar =
            document.querySelector(
                ".progress"
            );

        if (bar) {

            bar.style.width =
                progress * 100 + "%";
        }
    }
);


// ====================================
// LOADER
// ====================================

window.addEventListener(
    "load",

    () => {

        gsap.to(".loader", {

            opacity: 0,

            duration: 1,

            delay: 1,

            onComplete() {

                const loader =
                    document.querySelector(
                        ".loader"
                    );

                if (loader)
                    loader.remove();
            }
        });
    }
);


// ====================================
// PARTICLES
// ====================================

const symbols = [
    "⚖",
    "§",
    "🏛",
    "📜"
];

const particles =
    document.getElementById(
        "particles"
    );

if (particles) {

    for (let i = 0; i < 40; i++) {

        const p =
            document.createElement(
                "div"
            );

        p.className =
            "particle";

        p.innerHTML =
            symbols[
                Math.floor(
                    Math.random() * 4
                )
            ];

        p.style.left =
            Math.random() * 100 + "%";

        p.style.animationDuration =
            10 +
            Math.random() * 20 +
            "s";

        particles.appendChild(p);
    }
}
