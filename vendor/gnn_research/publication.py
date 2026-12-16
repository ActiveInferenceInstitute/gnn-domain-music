"""Project a held-out table onto a uniform, labelled scale."""


def comparison(summary):
    spec = summary["spec"]
    data = summary["phases"]["heldout"]
    names = [spec["baseline"], spec["proposal"]]
    names.extend(name for name in data["scores"] if name not in names)
    return dict(
        title="Held-out performance",
        unit=spec["unit"],
        labels=[name.replace("_", " ") for name in names],
        values=[data["scores"][k]["mean"] for k in names],
        caption="Mean "
        + spec["unit"]
        + " across the held-out worlds. "
        + ("Lower" if spec["direction"] == "min" else "Higher")
        + " values are preferred. The first two rows form the paired comparison.",
    )
