/*
 * Click to copy functionalities for all plots: 
 *
 *   (1) Structure plot: 
 *      - One click: opens the color picker for an element 
 *      - Double click: copies hover text to clipboard 
 *      - Users can double click on any y-axis junction ID or transcript ID to copy to clipboard 
 *   (2) Clustergrams:
 *      - Double click a cell: copies hover text to clipbooard 
 *      - Users can double click on any y-axis junction ID or transcript ID to copy to clipboard  
 *
 * Dash serves every .js file in assets/ automatically, so no Python wiring is needed.
 */
(function () {
    'use strict';

    var UNHOVER_GRACE_MS = 800;   // the two clicks of a double-click briefly cancel Plotly's hover
    var TICK_CLASS = /(^|\s)[xyz]\d*tick(\s|$)/;
    var LABEL_TOLERANCE_PX = 6;   // how far beside a label a click may land and still count
    var DOUBLE_CLICK_MS = 400;    // two presses this close together (and in the same place) are a double-click

    // read by the app's colour-picker callbacks, which wait this long before treating a click as single
    window.igDoubleClickMs = DOUBLE_CLICK_MS;
    window.igLastDoubleClickAt = 0;

    // ---- clipboard + feedback ---------------------------------------------------------------
    function copyToClipboard(text) {
        if (navigator.clipboard && window.isSecureContext) {
            return navigator.clipboard.writeText(text).catch(function () { return legacyCopy(text); });
        }
        return Promise.resolve(legacyCopy(text));
    }

    function legacyCopy(text) {
        var area = document.createElement('textarea');
        area.value = text;
        area.setAttribute('readonly', '');
        area.style.position = 'fixed';
        area.style.top = '-1000px';
        document.body.appendChild(area);
        area.select();
        try { document.execCommand('copy'); } catch (err) { /* nothing else to try */ }
        document.body.removeChild(area);
    }

    var toastTimer = null;
    function showToast(text) {
        var toast = document.getElementById('ig-copy-toast');
        if (!toast) {
            toast = document.createElement('div');
            toast.id = 'ig-copy-toast';
            toast.style.cssText = [
                'position:fixed', 'left:50%', 'bottom:28px', 'transform:translateX(-50%)',
                'max-width:70vw', 'padding:8px 14px', 'border-radius:6px', 'z-index:20000',
                'background:#301279', 'color:#fff', 'font-size:13px', 'font-family:inherit',
                'box-shadow:0 4px 14px rgba(0,0,0,0.3)', 'pointer-events:none',
                'white-space:nowrap', 'overflow:hidden', 'text-overflow:ellipsis',
                'transition:opacity 0.25s', 'opacity:0'
            ].join(';');
            document.body.appendChild(toast);
        }
        var firstLine = text.split('\n')[0];
        var extraLines = text.split('\n').length - 1;
        toast.textContent = 'Copied: ' + firstLine + (extraLines > 0 ? '  (+' + extraLines + ' more lines)' : '');
        toast.style.opacity = '1';
        clearTimeout(toastTimer);
        toastTimer = setTimeout(function () { toast.style.opacity = '0'; }, 1600);
    }

    // ---- text extraction ----------------------------------------------------------------------
    function htmlToPlainText(value) {
        return String(value)
            .replace(/<br\s*\/?>/gi, '\n')
            .replace(/<[^>]+>/g, '')
            .replace(/&nbsp;/g, ' ').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')
            .split('\n').map(function (line) { return line.trim(); })
            .filter(function (line) { return line.length > 0; })
            .join('\n');
    }

    // The hover box exactly as Plotly drew it (one line per <tspan class="line">)
    function hoverBoxText(gd) {
        var boxes = gd.querySelectorAll('.hoverlayer g.hovertext');
        var chunks = [];
        boxes.forEach(function (box) {
            var label = box.querySelector('text.nums');
            if (!label) { return; }
            var lines = label.querySelectorAll('tspan.line');
            var text = lines.length
                ? Array.prototype.map.call(lines, function (line) { return line.textContent; }).join('\n')
                : label.textContent;
            var name = box.querySelector('text.name');
            if (name && name.textContent.trim()) { text += '\n' + name.textContent.trim(); }
            chunks.push(text);
        });
        return htmlToPlainText(chunks.join('\n'));
    }

    // Fallback when the hover box is not in the page any more: rebuild the text from the point data
    function pointText(point) {
        if (!point) { return ''; }
        var text = point.text !== undefined ? point.text : point.hovertext;
        if (Array.isArray(text)) { text = text.join('\n'); }
        if (text === undefined || text === null || text === '') {
            var parts = [];
            ['y', 'x', 'z'].forEach(function (key) {
                if (point[key] !== undefined && point[key] !== null) { parts.push(key + ': ' + point[key]); }
            });
            text = parts.join('\n');
        }
        return htmlToPlainText(text);
    }

    // ---- which graphs copy on a single click -------------------------------------------------------
    // In the structure plots a single click opens the colour picker for a transcript / junction, so
    // there only a double-click copies. Everywhere else (clustergrams, ...) any click copies.
    var DOUBLE_CLICK_ONLY = '#atse-map, #top-barplot';

    function copiesOnSingleClick(gd) {
        return !(gd.closest && gd.closest(DOUBLE_CLICK_ONLY));
    }

    var lastCopy = { text: '', at: 0 };
    function copyOnce(text) {
        if (!text) { return false; }
        // a double-click also produces single-click events: copy the same text only once, but keep
        // confirming it, so that copying the same label again right away still gives feedback
        if (text === lastCopy.text && Date.now() - lastCopy.at < 700) { showToast(text); return true; }
        lastCopy = { text: text, at: Date.now() };
        copyToClipboard(text).then(function () { showToast(text); });
        return true;
    }

    // ---- remember what is being hovered in each graph ------------------------------------------
    function hoveredText(gd) {
        var hover = gd.__igHover;
        var stillHovering = hover && (hover.unhoveredAt === null || Date.now() - hover.unhoveredAt < UNHOVER_GRACE_MS);
        return hoverBoxText(gd) || (stillHovering ? hover.text : '');
    }

    function bindGraph(gd) {
        if (typeof gd.on !== 'function' || !gd._ev || gd._ev.__igCopyBound) { return; }
        gd._ev.__igCopyBound = true;

        gd.on('plotly_hover', function (eventData) {
            var point = eventData && eventData.points && eventData.points[0];
            gd.__igHover = { text: pointText(point), unhoveredAt: null };
            // the hover box is the most faithful source; read it once Plotly has drawn it
            setTimeout(function () {
                var drawn = hoverBoxText(gd);
                if (drawn && gd.__igHover && gd.__igHover.unhoveredAt === null) { gd.__igHover.text = drawn; }
            }, 0);
        });

        gd.on('plotly_unhover', function () {
            if (gd.__igHover && gd.__igHover.unhoveredAt === null) { gd.__igHover.unhoveredAt = Date.now(); }
        });

        // single click on a data point (clustergram cell, ...) - not in the structure plots
        gd.on('plotly_click', function (eventData) {
            if (!copiesOnSingleClick(gd)) { return; }
            var point = eventData && eventData.points && eventData.points[0];
            copyOnce(hoverBoxText(gd) || pointText(point));
        });

        // Plotly's own double-click event: a second route in case the browser's dblclick event is
        // swallowed by Plotly's drag handling (it is, on some axes / plot types)
        gd.on('plotly_doubleclick', function () {
            copyOnce(labelAt(gd, pointer.x, pointer.y) || hoveredText(gd));
        });
    }

    function bindAllGraphs() {
        document.querySelectorAll('.js-plotly-plot').forEach(bindGraph);
    }

    // ---- labels next to the plots ------------------------------------------------------------------
    // Row / column labels are axis tick labels (clustergrams), annotations placed beside the plot
    // (built-in structure plots) or a text trace (user structure plots). Both sit underneath Plotly's drag layers and never receive the mouse
    // event themselves, so find the label whose box contains the pointer instead.
    function labelAt(gd, clientX, clientY) {
        if (clientX === null || clientY === null) { return ''; }
        // tick labels, annotations (built-in structure plots) and text-trace labels (user structure plots)
        var candidates = gd.querySelectorAll(
            'g[class*="tick"] > text, g.annotation text.annotation-text, g.textpoint > text');
        // The label under the pointer; failing that, the nearest one within a few pixels, so a click
        // that lands in the gap between two rows or just beside a label still finds it.
        var best = null, bestDistance = LABEL_TOLERANCE_PX + 1;
        for (var i = 0; i < candidates.length; i++) {
            var node = candidates[i];
            var parentClass = node.parentNode.getAttribute('class') || '';
            var isFreeLabel = node.classList.contains('annotation-text') || /(^|\s)textpoint(\s|$)/.test(parentClass);
            if (!isFreeLabel && !TICK_CLASS.test(parentClass)) { continue; }
            var box = node.getBoundingClientRect();
            if (box.width === 0 && box.height === 0) { continue; }
            var dx = Math.max(box.left - clientX, 0, clientX - box.right);
            var dy = Math.max(box.top - clientY, 0, clientY - box.bottom);
            var distance = Math.max(dx, dy);
            if (distance < bestDistance) {
                best = node;
                bestDistance = distance;
                if (distance === 0) { break; }
            }
        }
        return best ? htmlToPlainText(best.getAttribute('data-unformatted') || best.textContent) : '';
    }

    // The graph under the pointer. event.target is not reliable for this: while a mouse button is
    // down Plotly covers the page with its own drag layer, so the event may be targeted at <body>.
    function graphAt(event) {
        var target = event.target;
        if (target && typeof target.closest === 'function') {
            var direct = target.closest('.js-plotly-plot');
            if (direct) { return direct; }
        }
        var graphs = document.querySelectorAll('.js-plotly-plot');
        for (var i = 0; i < graphs.length; i++) {
            var box = graphs[i].getBoundingClientRect();
            if (box.width > 0 && box.height > 0 &&
                event.clientX >= box.left && event.clientX <= box.right &&
                event.clientY >= box.top && event.clientY <= box.bottom) {
                return graphs[i];
            }
        }
        return null;
    }

    // ---- mouse events ----------------------------------------------------------------------------------
    var pointer = { x: null, y: null, downX: null, downY: null, downAt: 0 };
    document.addEventListener('mousemove', function (event) {
        pointer.x = event.clientX;
        pointer.y = event.clientY;
    }, true);
    document.addEventListener('mousedown', function (event) {
        // Our own double-click detection, from the two presses: the browser's dblclick event does not
        // always arrive (Plotly's drag handling takes over the mouse on the plot and on the strips
        // along its edges, which is where the row labels start).
        var now = Date.now();
        var isSecondPress = event.button === 0 && pointer.downX !== null &&
            now - pointer.downAt < DOUBLE_CLICK_MS &&
            Math.abs(event.clientX - pointer.downX) <= 4 && Math.abs(event.clientY - pointer.downY) <= 4;
        pointer.x = pointer.downX = event.clientX;
        pointer.y = pointer.downY = event.clientY;
        pointer.downAt = isSecondPress ? 0 : now;   // a third press starts a new sequence
        if (isSecondPress) {
            window.igLastDoubleClickAt = now;
            var gd = graphAt(event);
            if (gd) { copyOnce(labelAt(gd, event.clientX, event.clientY) || hoveredText(gd)); }
        }
    }, true);

    // double-click: every graph - a label, or the hover text of the element under the pointer
    document.addEventListener('dblclick', function (event) {
        var gd = graphAt(event);
        if (!gd) { return; }
        window.igLastDoubleClickAt = Date.now();
        copyOnce(labelAt(gd, event.clientX, event.clientY) || hoveredText(gd));
    }, true);  // capture phase: runs before Plotly's own double-click handling (zoom reset)

    // single click: labels and hovered elements of every graph except the structure plots
    document.addEventListener('click', function (event) {
        var moved = pointer.downX !== null &&
            (Math.abs(event.clientX - pointer.downX) > 4 || Math.abs(event.clientY - pointer.downY) > 4);
        if (moved) { return; }  // that was a drag (zoom / pan), not a click
        var gd = graphAt(event);
        if (!gd || !copiesOnSingleClick(gd)) { return; }
        copyOnce(labelAt(gd, event.clientX, event.clientY) || hoveredText(gd));
    }, true);

    // Graphs are created and re-created by Dash at any time, so keep looking for new ones
    setInterval(bindAllGraphs, 1000);
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', bindAllGraphs);
    } else {
        bindAllGraphs();
    }
})();
