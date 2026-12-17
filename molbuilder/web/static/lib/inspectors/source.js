/* Source-file inspector: paginated read-only listing for .fdf / .py /
 * .json / .log / .txt / .md files the user wants to peek at without
 * leaving the page.
 *
 * Fetches the server's own window through ``ctx.readRange`` -- the page
 * naming no byte count (`web-api.md`, the files row) -- appends chunks as
 * the user scrolls near the bottom, and offers an explicit "Jump to end"
 * for the tail of a large log, one window long, so the DOM grows only with
 * what the user has actually scrolled past.
 */
(function (root) {
    "use strict";

    // Threshold (in pixels) for auto-loading the next page as the
    // user scrolls.  When ``scrollTop + clientHeight >= scrollHeight
    // - NEXT_PAGE_TRIGGER_PX``, the inspector fetches the next
    // chunk.  Picked to give a smooth "infinite scroll" feel without
    // double-firing on a single scroll event.
    const NEXT_PAGE_TRIGGER_PX = 200;

    const inspector = {
        name:        "source",
        displayName: "Source file",
        // Source matches generic text types (configs, scripts, READMEs)
        // and is the /results catch-all viewer.  It is NOT a "result"
        // inspector: the tab-level file-picker dropdown explicitly
        // skips files whose match resolves here, otherwise the picker
        // would flood with .fdf / .py / .json / .txt / .md files that
        // are inputs/configs, not results the user wants to inspect.
        isResult:    false,
        // Source inspector intentionally does NOT claim ``.out`` --
        // the trajectory inspector takes those (SIESTA's redirected
        // stdout parses to a frame trajectory; a raw text view of a
        // multi-MB SIESTA .out goes through the source inspector
        // ONLY via an explicit /results sidebar pick on the .out
        // file, which the trajectory inspector already eats first).
        match:       (file) => {
            const lower = file.toLowerCase();
            return lower.endsWith(".fdf")
                || lower.endsWith(".py")
                || lower.endsWith(".log")
                || lower.endsWith(".json")
                || lower.endsWith(".txt")
                || lower.endsWith(".md");
        },

        mount(host, file, ctx) {
            host.innerHTML = "";

            // ---- DOM scaffold ---------------------------------- //
            const card = document.createElement("section");
            card.className = "card inspector-card source-card";

            const header = document.createElement("header");
            header.className = "inspector-card-header";
            const title = document.createElement("h2");
            title.className = "inspector-card-title";
            title.textContent = "Source — " + _basename(file);
            header.appendChild(title);

            // Status / progress strip + a Jump-to-end button.
            const controls = document.createElement("div");
            controls.className = "source-controls";
            const status = document.createElement("span");
            status.className = "source-status";
            status.textContent = "Loading…";
            controls.appendChild(status);
            const jumpEnd = document.createElement("button");
            jumpEnd.type = "button";
            jumpEnd.className = "source-jump-end";
            jumpEnd.textContent = "Jump to end";
            jumpEnd.disabled = true;
            controls.appendChild(jumpEnd);
            header.appendChild(controls);
            card.appendChild(header);

            const scroller = document.createElement("div");
            scroller.className = "source-scroller";
            const pre = document.createElement("pre");
            pre.className = "source-body";
            scroller.appendChild(pre);
            card.appendChild(scroller);

            host.appendChild(card);

            // ---- State ----------------------------------------- //
            //
            // ``mode`` tracks WHICH end of the file the user is
            // currently paging through.  Starts in "head" (forward
            // pagination from byte 0).  "Jump to end" switches to
            // "tail" mode where successive loads PREPEND earlier
            // bytes (so the user sees the last N bytes and can
            // scroll BACKWARDS through the file).
            //
            // Mixing the two within a single mount is intentionally
            // not supported -- switching modes mid-session would
            // require gap detection + a "..." separator UI that's
            // a v3 problem.

            const state = {
                mode:       "head",   // "head" | "tail"
                offset:     0,        // start byte of the first chunk
                length:     0,        // total bytes loaded so far
                fileSize:   null,
                sizeWords:  "",       // the file's size, the server's words
                window:     null,     // the server's read window, in bytes
                disposed:   false,
                loading:    false,
                eof:        false,
                error:      null,
            };

            // ---- Range-fetch helper --------------------------- //

            function _fetchRange(offset) {
                // Read the byte window through the framework-injected reader
                // (ctx.readRange -> projects.readRange, the ONE byte layer); the handler
                // never hand-rolls an /api/files/* fetch.  The window is the
                // server's (`window_bytes` in its answer).
                return ctx.readRange(file, offset);
            }

            function _renderStatus() {
                if (state.error) {
                    status.textContent = "Error: " + state.error;
                    root.molbuilder.status.tone(status, "error");
                    return;
                }
                root.molbuilder.status.tone(status, null);
                if (state.fileSize === null) {
                    status.textContent = "Loading…";
                    return;
                }
                const verb = state.mode === "tail"
                    ? "tail (latest)"
                    : "head";
                const pct = state.fileSize === 0
                    ? 100
                    : Math.round(100 * state.length / state.fileSize);
                // THE SIZE IN THE SERVER'S WORDS (`size_words`), the share
                // shown beside it.
                status.textContent =
                    "Showing " + verb + ": " + pct + "% of "
                    + state.sizeWords;
            }

            function _loadInitial() {
                state.loading = true;
                _renderStatus();
                _fetchRange(0).then((r) => {
                    if (state.disposed) return;
                    state.loading = false;
                    if (!r.ok) {
                        state.error = r.error || "unknown read error";
                        _renderStatus();
                        return;
                    }
                    state.offset    = r.offset;
                    state.length    = r.length;
                    state.fileSize  = r.file_size;
                    state.sizeWords = r.size_words;
                    state.window    = r.window_bytes;
                    state.eof       = r.eof;
                    pre.textContent = r.text || "";
                    jumpEnd.disabled = state.eof;
                    _renderStatus();
                });
            }

            function _loadNextPage() {
                if (state.loading || state.eof) return;
                if (state.mode !== "head") return;
                state.loading = true;
                _renderStatus();
                const nextOffset = state.offset + state.length;
                _fetchRange(nextOffset).then((r) => {
                    if (state.disposed) return;
                    state.loading = false;
                    if (!r.ok) {
                        state.error = r.error || "read failed";
                        _renderStatus();
                        return;
                    }
                    // Append to the existing text.  Using textContent +
                    // string concatenation is correct for the
                    // happy path; for files in the 10s of MB this
                    // keeps node count at 1 (one large text node)
                    // rather than ballooning DOM with one node
                    // per page.
                    pre.textContent = pre.textContent + (r.text || "");
                    state.length += r.length;
                    state.eof    = r.eof;
                    jumpEnd.disabled = state.eof;
                    _renderStatus();
                });
            }

            function _loadTail() {
                if (state.loading) return;
                state.loading = true;
                state.mode    = "tail";
                state.eof     = true;
                _renderStatus();
                // Negative offset = the last N bytes: one window of the
                // server's, as the first answer said it (the button waits
                // on that answer).  Server clamps if the file is smaller.
                _fetchRange(-state.window).then((r) => {
                    if (state.disposed) return;
                    state.loading = false;
                    if (!r.ok) {
                        state.error = r.error || "tail read failed";
                        _renderStatus();
                        return;
                    }
                    state.offset    = r.offset;
                    state.length    = r.length;
                    state.fileSize  = r.file_size;
                    state.sizeWords = r.size_words;
                    pre.textContent = r.text || "";
                    jumpEnd.disabled = true;   // already at the end
                    _renderStatus();
                    // Scroll to the bottom so the user lands on the
                    // most-recent line, not the start of the chunk.
                    scroller.scrollTop = scroller.scrollHeight;
                });
            }

            // ---- Scroll-driven auto-load ----------------------- //
            function _onScroll() {
                if (state.disposed) return;
                if (state.eof || state.loading) return;
                if (state.mode !== "head") return;
                const remaining = scroller.scrollHeight
                                - scroller.scrollTop
                                - scroller.clientHeight;
                if (remaining < NEXT_PAGE_TRIGGER_PX) {
                    _loadNextPage();
                }
            }
            scroller.addEventListener("scroll", _onScroll);
            jumpEnd.addEventListener("click", _loadTail);

            _loadInitial();

            return {
                dispose() {
                    state.disposed = true;
                    try { scroller.removeEventListener("scroll", _onScroll); }
                    catch (_) { /* ignore */ }
                    try { jumpEnd.removeEventListener("click", _loadTail); }
                    catch (_) { /* ignore */ }
                    host.innerHTML = "";
                },
            };
        },
    };

    /* THE ONE PATH DOOR (`lib/path-utils.js`), which the page header
     * loads; read when called. */
    const _basename = (p) => window.molbuilder.path.basename(p);

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.inspectors = root.molbuilder.inspectors || {};
    root.molbuilder.inspectors.sourceInspector = inspector;
    if (root.molbuilder.inspectors.register) {
        root.molbuilder.inspectors.register(inspector);
    }
})(typeof window !== "undefined" ? window : this);
