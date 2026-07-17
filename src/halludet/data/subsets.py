def _stratified_subset(test_samples, n):
    def get_type(s):
        if not s.get("labels"):
            return "none"
        fl = s["labels"][0]
        t  = (fl.get("type") or fl.get("label_type") or
              fl.get("hallucination_type") or fl.get("category") or fl.get("label") or "none")
        t  = str(t).lower().strip()
        return {"0": "contradictory", "1": "unsupported", "2": "fabricated",
                "contradiction": "contradictory",
                "unsupported_assertion": "unsupported"}.get(t, t)

    contradictory = [s for s in test_samples if get_type(s) == "contradictory"][:15]
    unsupported   = [s for s in test_samples if get_type(s) == "unsupported"][:15]
    fabricated    = [s for s in test_samples if get_type(s) == "fabricated"][:15]
    diverse       = contradictory + unsupported + fabricated
    picked_ids    = {id(s) for s in diverse}
    others        = [s for s in test_samples if id(s) not in picked_ids]
    remaining     = n - len(diverse)
    result        = diverse + others[:max(0, remaining)]

    print(f"  [DEBUG] Stratified test: {len(contradictory)} contradictory, "
          f"{len(unsupported)} unsupported, {len(fabricated)} fabricated, "
          f"{len(result)-len(diverse)} other")
    return result
