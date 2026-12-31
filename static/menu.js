document.addEventListener('DOMContentLoaded', function() {
    const menuToggle = document.querySelector('.menu-toggle');
    const sidebar = document.querySelector('.sidebar');
    const pageContainer = document.querySelector('.page-container');
    const content = document.querySelector('.main-content > .container');

    // The menu is now positioned off-screen by default via CSS.
    // This script handles the open/close classes plus focus/ARIA state so the
    // off-screen sidebar isn't tabbable and screen readers know its state.

    const phoneQuery = window.matchMedia ? window.matchMedia('(max-width: 768px)') : null;
    const isPhone = () => !!(phoneQuery && phoneQuery.matches);
    const calmQuery = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
    const isCalm = () => !!(calmQuery && calmQuery.matches);

    const catcher = document.createElement('div');
    catcher.className = 'sidebar-catcher';
    catcher.setAttribute('aria-hidden', 'true');
    document.body.appendChild(catcher);

    sidebar.querySelectorAll('.sidebar-nav > li').forEach((row, index) => {
        row.style.setProperty('--menu-row', index);
    });

    const currentEntry = () => {
        const active = sidebar.querySelector('a.active');
        const closedGroup = active && active.closest('.has-submenu:not(.open)');
        return closedGroup ? closedGroup.querySelector('.submenu-toggle') : active;
    };

    const revealInSidebar = (element, { smooth = false } = {}) => {
        if (!element) return;
        const style = getComputedStyle(sidebar);
        const box = sidebar.getBoundingClientRect();
        const target = element.getBoundingClientRect();
        const above = target.top - box.top - parseFloat(style.scrollPaddingTop);
        const below = target.bottom - box.bottom + parseFloat(style.scrollPaddingBottom);
        const distance = below > 0 ? Math.min(below, above) : Math.min(above, 0);
        if (distance) sidebar.scrollBy({ top: distance, behavior: smooth && !isCalm() ? 'smooth' : 'auto' });
    };

    const focusInSidebar = () => {
        const target = currentEntry() || sidebar.querySelector('a, button');
        if (target) target.focus({ preventScroll: true });
    };

    let contentSlide = null;
    const slideContent = (isOpening, applyState) => {
        if (!content || !content.animate || isPhone() || isCalm()) {
            applyState();
            return;
        }
        const before = content.getBoundingClientRect().left;
        if (contentSlide) contentSlide.cancel();
        applyState();
        const shift = before - content.getBoundingClientRect().left;
        pageContainer.classList.toggle('menu-sliding', shift !== 0);
        if (!shift) return;
        contentSlide = content.animate(
            [{ transform: `translateX(${shift}px)` }, { transform: 'none' }],
            {
                duration: isOpening ? 280 : 200,
                easing: isOpening ? 'cubic-bezier(0.22, 0.8, 0.24, 1)' : 'cubic-bezier(0.4, 0, 0.6, 1)'
            }
        );
        contentSlide.onfinish = () => pageContainer.classList.remove('menu-sliding');
    };

    // Keep the toggle's aria-expanded in sync and make the off-screen sidebar
    // unreachable (inert removes it from tab order + a11y tree; aria-hidden is a
    // fallback for engines without inert support).
    const setSidebarA11y = (isOpen) => {
        if (menuToggle) menuToggle.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
        if (isOpen) {
            sidebar.removeAttribute('inert');
            sidebar.removeAttribute('aria-hidden');
        } else {
            sidebar.setAttribute('inert', '');
            sidebar.setAttribute('aria-hidden', 'true');
        }
    };

    // Fixed elements attach to the LAYOUT viewport: under pinch-zoom the
    // visual viewport pans away from it and the open menu's bottom edge
    // appears mid-screen. While open, pin the sidebar to the visual viewport.
    const syncSidebarToVisualViewport = () => {
        if (!window.visualViewport) return;
        if (!sidebar.classList.contains('open')) {
            sidebar.style.top = '';
            sidebar.style.left = '';
            sidebar.style.height = '';
            return;
        }
        const vv = window.visualViewport;
        sidebar.style.top = vv.offsetTop + 'px';
        sidebar.style.left = vv.offsetLeft + 'px';
        sidebar.style.height = vv.height + 'px';
    };
    if (window.visualViewport) {
        window.visualViewport.addEventListener('resize', syncSidebarToVisualViewport);
        window.visualViewport.addEventListener('scroll', syncSidebarToVisualViewport);
    }

    // Function to open the menu
    const openMenu = ({ focus = true } = {}) => {
        slideContent(true, () => {
            sidebar.classList.add('open', 'entering');
            document.documentElement.classList.add('sidebar-open');
        });
        if (!isPhone()) localStorage.setItem('menuOpen', 'true');
        setSidebarA11y(true);
        syncSidebarToVisualViewport();
        revealInSidebar(currentEntry());
        if (focus) focusInSidebar();
    };

    // Function to close the menu
    const closeMenu = ({ returnFocus = false } = {}) => {
        slideContent(false, () => {
            sidebar.classList.remove('open', 'entering');
            document.documentElement.classList.remove('sidebar-open');
        });
        localStorage.setItem('menuOpen', 'false');
        setSidebarA11y(false);
        syncSidebarToVisualViewport();
        if (returnFocus && menuToggle) menuToggle.focus();
    };

    // Sync classes if menu was opened by FOUC prevention script (don't steal
    // focus on load); otherwise mark the closed sidebar inert.
    if (document.documentElement.classList.contains('sidebar-open') && isPhone()) {
        document.documentElement.classList.remove('sidebar-open');
        setSidebarA11y(false);
    } else if (document.documentElement.classList.contains('sidebar-open')) {
        sidebar.classList.add('open');
        setSidebarA11y(true);
        syncSidebarToVisualViewport();
        revealInSidebar(currentEntry());
    } else {
        setSidebarA11y(false);
    }

    // Event listener for the menu toggle button
    if (menuToggle) {
        menuToggle.addEventListener('click', (e) => {
            e.stopPropagation(); // Prevent this click from being caught by the document listener
            if (sidebar.classList.contains('open')) {
                closeMenu();
            } else {
                openMenu();
            }
        });
    }

    // Close menu when clicking outside of it
    document.addEventListener('click', (e) => {
        // If the sidebar is open and the click is not the toggle button or inside the sidebar
        if (sidebar.classList.contains('open') && !menuToggle.contains(e.target) && !sidebar.contains(e.target)) {
            closeMenu();
        }
    });

    // Escape closes the menu and returns focus to the toggle
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && sidebar.classList.contains('open')) {
            closeMenu({ returnFocus: true });
        }
    });

    catcher.addEventListener('click', (e) => {
        e.stopPropagation();
        closeMenu();
    });

    sidebar.addEventListener('click', (e) => {
        const link = e.target.closest ? e.target.closest('a[href]') : null;
        if (!link || !isPhone() || !sidebar.classList.contains('open')) return;
        setTimeout(() => closeMenu(), 0);
    });

    const closeTooltips = (except) => {
        document.querySelectorAll('.info-tooltip.is-open').forEach(tip => {
            if (tip !== except) tip.classList.remove('is-open', 'tip-above');
        });
    };

    const toggleTooltip = (tip, { blurOnClose = false } = {}) => {
        closeTooltips(tip);
        if (!tip.classList.contains('is-open')) {
            tip.classList.toggle('tip-above', tip.getBoundingClientRect().top > window.innerHeight / 2);
            tip.classList.add('is-open');
            return;
        }
        tip.classList.remove('is-open', 'tip-above');
        if (blurOnClose && document.activeElement === tip) tip.blur();
    };

    document.querySelectorAll('span.info-tooltip:not([tabindex])').forEach(tip => {
        tip.setAttribute('tabindex', '0');
    });

    document.addEventListener('click', (e) => {
        const tip = e.target.closest ? e.target.closest('.info-tooltip') : null;
        if (!tip) {
            closeTooltips(null);
            return;
        }
        e.preventDefault();
        e.stopPropagation();
        toggleTooltip(tip, { blurOnClose: true });
    }, true);

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            closeTooltips(null);
            return;
        }
        if (e.key !== 'Enter' && e.key !== ' ') return;
        const tip = e.target.closest ? e.target.closest('span.info-tooltip') : null;
        if (!tip || tip !== e.target) return;
        e.preventDefault();
        toggleTooltip(tip);
    });

    // --- Submenu accordion toggle ---
    document.querySelectorAll('.has-submenu > .submenu-toggle').forEach(toggle => {
        toggle.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            const parent = toggle.closest('.has-submenu');
            const isOpen = parent.classList.toggle('open');
            toggle.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
            if (isOpen && isCalm()) revealInSidebar(parent);
        });
    });

    sidebar.addEventListener('transitionend', (e) => {
        if (e.propertyName !== 'grid-template-rows') return;
        const group = e.target.closest('.has-submenu.open');
        if (group) revealInSidebar(group, { smooth: true });
    });

    /* --- Dark Mode Logic --- */
    const darkModeToggle = document.getElementById('dark-mode-toggle');
    const body = document.body;

    // The button is icon only: menu.css picks the glyph, the label says the action
    const updateToggleUI = (isDark) => {
        if (darkModeToggle) {
            darkModeToggle.setAttribute('aria-pressed', isDark);
            darkModeToggle.setAttribute('aria-label', isDark ? 'Switch to light mode' : 'Switch to dark mode');
            darkModeToggle.setAttribute('title', isDark ? 'Light mode' : 'Dark mode');
        }
    };

    /* html and body must always carry the class together: the stylesheet has
       rules keyed on each of them, so leaving one behind paints half the page
       in the other theme. */
    const applyTheme = (isDark) => {
        body.classList.toggle('dark-mode', isDark);
        document.documentElement.classList.toggle('dark-mode', isDark);
        updateToggleUI(isDark);
    };

    // Check saved preference or system preference
    const savedTheme = localStorage.getItem('theme');
    const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;

    applyTheme(savedTheme === 'dark' || (!savedTheme && prefersDark));

    // Toggle click handler
    if (darkModeToggle) {
        darkModeToggle.addEventListener('click', (e) => {
            e.preventDefault();
            e.stopPropagation();
            const isDark = !body.classList.contains('dark-mode');
            applyTheme(isDark);
            localStorage.setItem('theme', isDark ? 'dark' : 'light');
        });
    }

    // Listen for system preference changes
    if (window.matchMedia) {
        window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
            // Only auto-switch if user hasn't manually set preference
            if (!localStorage.getItem('theme')) {
                applyTheme(e.matches);
            }
        });
    }

});
