# cython: language_level=3

cpdef tuple apply_event(
    dict bids,
    dict asks,
    str action,
    list bid_updates,
    list ask_updates,
    object prev_bb,
    object prev_ba,
):
    """Apply updates and return (new_best_bid, new_best_ask) as Python floats or None.

    Snapshot path: clears book, rescans for best. Update path: tracks best
    incrementally from prev_bb/prev_ba; only rescans when the best level was
    removed (which cannot be resolved from updates alone).
    """
    cdef double cur_bb = 0.0, cur_ba = 0.0
    cdef bint have_bb, have_ba
    cdef bint rescan_bids = False, rescan_asks = False
    cdef Py_ssize_t i, n
    cdef tuple upd
    cdef double p, sz
    cdef int no

    if action == "snapshot":
        bids.clear()
        asks.clear()
        _apply_side(bids, bid_updates)
        _apply_side(asks, ask_updates)
        return (
            max(bids) if bids else None,
            min(asks) if asks else None,
        )

    have_bb = prev_bb is not None
    if have_bb:
        cur_bb = <double>prev_bb
    have_ba = prev_ba is not None
    if have_ba:
        cur_ba = <double>prev_ba

    n = len(bid_updates)
    for i in range(n):
        upd = bid_updates[i]
        p = upd[0]
        sz = upd[1]
        no = upd[2]
        if sz == 0.0:
            bids.pop(p, None)
            if have_bb and p == cur_bb:
                rescan_bids = True
        else:
            bids[p] = (sz, no)
            if (not have_bb) or p > cur_bb:
                cur_bb = p
                have_bb = True

    n = len(ask_updates)
    for i in range(n):
        upd = ask_updates[i]
        p = upd[0]
        sz = upd[1]
        no = upd[2]
        if sz == 0.0:
            asks.pop(p, None)
            if have_ba and p == cur_ba:
                rescan_asks = True
        else:
            asks[p] = (sz, no)
            if (not have_ba) or p < cur_ba:
                cur_ba = p
                have_ba = True

    if rescan_bids:
        if bids:
            cur_bb = max(bids)
            have_bb = True
        else:
            have_bb = False
    if rescan_asks:
        if asks:
            cur_ba = min(asks)
            have_ba = True
        else:
            have_ba = False

    return (
        cur_bb if have_bb else None,
        cur_ba if have_ba else None,
    )


cdef void _apply_side(dict book, list updates):
    cdef Py_ssize_t i
    cdef Py_ssize_t n = len(updates)
    cdef object update
    cdef double price
    cdef double size
    cdef int num_orders

    for i in range(n):
        update = updates[i]
        price = update[0]
        size = update[1]
        num_orders = update[2]
        if size == 0.0:
            book.pop(price, None)
        else:
            book[price] = (size, num_orders)


cpdef tuple build_events_batch(
    const long[:] tss,
    const unsigned int[:] seqs,
    list actions,
    const unsigned char[:] sides_is_bid,
    const double[:] prices,
    const double[:] sizes,
    const unsigned int[:] num_orders_arr,
    long cur_seq,
    long cur_ts,
    object cur_action,
    list cur_bids,
    list cur_asks,
    list out_events,
    object event_cls,
):
    """Group sorted (seq, side, price, ...) rows into Event objects.

    Continuation state (cur_seq/cur_ts/cur_action/cur_bids/cur_asks) threads
    across batches so a seq spanning a batch boundary still groups correctly.
    Emits completed Events into out_events; returns updated state.
    """
    cdef Py_ssize_t n = seqs.shape[0]
    cdef Py_ssize_t i
    cdef long s
    cdef tuple tup

    for i in range(n):
        s = <long>seqs[i]
        if s != cur_seq:
            if cur_seq != -1:
                out_events.append(
                    event_cls(cur_ts, cur_seq, cur_action, cur_bids, cur_asks)
                )
            cur_seq = s
            cur_ts = tss[i]
            cur_action = actions[i]
            cur_bids = []
            cur_asks = []
        tup = (prices[i], sizes[i], <unsigned int>num_orders_arr[i])
        if sides_is_bid[i]:
            cur_bids.append(tup)
        else:
            cur_asks.append(tup)

    return (cur_seq, cur_ts, cur_action, cur_bids, cur_asks)
