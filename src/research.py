"""Choose Dev examples, review them, then revise the written Playbook."""
from math import ceil
from pathlib import Path
import tempfile
import time

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .protocol import (FUNPLUS_OBSERVATION_MODE, FUNPLUS_PROTOCOLS, InfrastructureError,
                       build_trials, canonical_json, load_json, retryable_provider_error,
                       safe_error, sha256_json, strict_json)
from .provider import FunPlusBackend
from .video import VideoObserver

RESEARCH = (Path(__file__).resolve().parents[1] / "task/instruction.md").read_text(encoding="utf-8").strip()


class ResearchBackend(FunPlusBackend):
    max_output_tokens = 12000


def research_call(backend, content, schema, audit_path, phase):
    final = phase in {"research-revise", "research-joint-revise"}
    backend.max_output_tokens = 24000 if final else ResearchBackend.max_output_tokens
    backend.response_schema = {"type": "object", "properties": schema, "required": list(schema),
                               "additionalProperties": False}
    messages = [{"role": "system", "content": [{"type": "text", "text": RESEARCH}]},
                {"role": "user", "content": content}]
    for attempt in range(1, 4):
        started = time.monotonic()
        record = {"phase": phase, "attempt": attempt,
                  "images": sum(block["type"] == "image" for block in content)}
        try:
            response = backend.respond(messages, timeout_seconds=300,
                                       max_response_characters=16384, max_response_bytes=65536)
            record.update(response)
            return strict_json(response["text"])
        except InfrastructureError as error:
            record.update(error=safe_error(error)["code"], http_status=error.http_status,
                          charged_usage=error.charged_usage)
            if attempt == 3 or not retryable_provider_error(error, native_video=True):
                raise
        finally:
            with audit_path.open("a", encoding="utf-8") as output:
                output.write(canonical_json({**record, "provider": backend.request_metadata,
                                             "elapsed_seconds": time.monotonic() - started}) + "\n")
        time.sleep(20 * attempt)
    raise RuntimeError("Research retries exhausted")


def saved_research(audit, phase):
    if audit.is_file():
        for line in reversed(audit.read_text().splitlines()):
            row = strict_json(line)
            if row.get("phase") == phase and "text" in row and "error" not in row:
                return strict_json(row["text"])
    return None


def select_uniform_review(backend, audit, records, previous, score, manifest_hash, *, joint_review=False):
    """Shuffle the Dev list each round and select six distinct pairs."""
    folder = audit.parent
    version = int(folder.name.removeprefix("v"))
    if len(records) < 6:
        raise ValueError("Uniform research requires at least six Dev pairs")
    order = sorted(records, key=lambda pair: sha256_json([manifest_hash, version, pair]))
    # Use a list: canonical JSON sorts dictionary keys, which would undo the shuffle.
    overview = [{"pair": pair, **records[pair]} for pair in order]
    history = {}
    for index in range(version if not joint_review else 0):
        parent = folder.parent / f"v{index:02d}"
        path = parent / "revision.json"
        if path.is_file():
            revision = load_json(path)
            history[parent.name] = {key: revision[key] for key in
                                    ("hypothesis", "analysis", "reviewed_pairs", "review_evidence")
                                    if key in revision}
    catalog = [{"round": name, "hypothesis": note.get("hypothesis"),
                "reviewed_pairs": note["reviewed_pairs"]} for name, note in history.items()]
    prompt = (f"Current Playbook:\n{previous}\nDev accuracy: {score:.2%}\n"
              f"Dev records in this round's presentation order:\n{canonical_json(overview)}\n"
              f"Earlier Dev notebook entries:\n{canonical_json(catalog)}\n"
              "Select exactly six distinct listed Dev pairs. Include mistakes and correct comparisons "
              "across ads. State the hypothesis to investigate. Select any earlier notebook rounds "
              "whose full evidence and error analysis you want to read before drafting the next Playbook; "
              "return an empty read_rounds list if none.")
    array = {"type": "array", "items": {"type": "string"}}
    schema = {"pairs": array, "hypothesis": {"type": "string"}, "read_rounds": array}
    phase = "research-joint-select" if joint_review else "research-select"
    if joint_review:
        prompt = (f"Current Playbook:\n{previous}\nDev accuracy: {score:.2%}\n"
                  f"Dev records in this round's presentation order:\n{canonical_json(overview)}\n"
                  "Select exactly six distinct listed Dev pairs. Include mistakes and correct comparisons "
                  "across ads. State the hypothesis to investigate.")
        del schema["read_rounds"]
    for attempt in range(3):
        picked = saved_research(audit, phase) if attempt == 0 else None
        if picked is None:
            picked = research_call(backend, [{"type": "text", "text": prompt}], schema, audit, phase)
        pairs, reads = picked.get("pairs"), [] if joint_review else picked.get("read_rounds")
        if (isinstance(pairs, list) and len(pairs) == 6
                and all(isinstance(k, str) and k in records for k in pairs) and len(set(pairs)) == 6
                and isinstance(reads, list) and all(isinstance(k, str) and k in history for k in reads)
                and isinstance(picked.get("hypothesis"), str) and picked["hypothesis"].strip()):
            notes = {name: history[name] for name in reads}
            return pairs, picked["hypothesis"].strip(), notes, order
        prompt += "\nInvalid selection. Use six distinct listed pair IDs."
        if not joint_review:
            prompt += " Request only listed notebook rounds."
    raise ValueError("Research selection did not contain six valid pairs and valid notebook references")


def write_review_sheet(frames, path, *, single_video):
    columns = 5
    rows = sum(ceil(len(sequence) / columns) for sequence in frames.values())
    # Bound the canvas for a joint review request, including for longer clips.
    width = min(220, 550 // rows) if single_video else min(200, 720 // rows)
    height = round(width * 844 / 390)
    label_height = 24
    row_height = height + label_height
    canvas = Image.new("RGB", (columns * width, rows * row_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    row = 0
    for alias, sequence in frames.items():
        for index, frame in enumerate(sequence):
            x = index % columns * width
            y = (row + index // columns) * row_height
            draw.text((x + 4, y + 2), f"{alias} | {frame['time_ms']} ms", fill="black", font=font)
            with Image.open(frame["path"]) as original:
                tile = ImageOps.contain(original, (width, height), method=Image.Resampling.LANCZOS)
                canvas.paste(tile, (x + (width - tile.width) // 2, y + label_height))
        row += ceil(len(sequence) / columns)
    canvas.save(path, format="PNG")
    # Twelve base64 image blocks must fit beneath the provider's 32 MiB request limit.
    while single_video and path.stat().st_size > 1_850_000:
        canvas = canvas.resize((canvas.width * 4 // 5, canvas.height * 4 // 5), Image.Resampling.LANCZOS)
        canvas.save(path, format="PNG")
    path.chmod(0o600)
    return path


def uniform_review_sheets(observer, frame_budget, layout):
    aliases = ("C1", "C2")
    frames = {alias: observer.fixed_overview(alias, frame_budget // len(aliases)) for alias in aliases}
    directory = observer.scratch_root
    if layout == "video":
        sheets = [
            write_review_sheet({alias: sequence}, directory / f"review-{alias}.png", single_video=True)
            for alias, sequence in frames.items()
        ]
    else:
        sheets = [write_review_sheet(frames, directory / "review-sheet.png", single_video=False)]
    return sheets, {alias: [frame["time_ms"] for frame in sequence] for alias, sequence in frames.items()}


def revise(manifest, data, predictions, previous, profile, audit, score, *, joint_review=False,
           sheet_layout="pair"):
    answers = load_json(data / "answers.json")["groups"]
    stats = load_json(data / "pair_statistics.json")["groups"]
    trials = {trial["group_id"]: trial for trial in build_trials(manifest)}
    records = {}
    for row in predictions["records"]:
        pair = row["group_id"]
        aliases = trials[pair]["aliases"]
        label = answers[pair]
        correct = next(alias for alias in aliases if aliases[alias]["candidate_id"] in label["winners"])
        records[pair] = {"pick": row["choice"], "winner": correct,
                         "gap_pp": round(float(stats[pair]["absolute_gap_pp"]), 2)}
    text = lambda value: {"type": "text", "text": value}
    overview = (f"Dev score: {score:.2%}. Current Playbook:\n{previous}\n\n"
                "All Dev records as pair ID -> [model choice, correct choice, absolute gap in pp]:\n"
                + canonical_json({key: [row["pick"], row["winner"], row["gap_pp"]]
                                  for key, row in records.items()}))
    with tempfile.TemporaryDirectory(prefix="playable-research-") as scratch:
        scratch = Path(scratch).resolve()
        backend = ResearchBackend(profile, profile_sha256=sha256_json(profile), allowed_scratch_root=scratch,
                                  dataset_scope="dev", manifest_sha256=sha256_json(manifest))
        uniform = FUNPLUS_PROTOCOLS[FUNPLUS_OBSERVATION_MODE]
        uniform_review = profile["protocol_sha256"] == sha256_json(uniform)
        if joint_review and not uniform_review:
            raise ValueError("Joint sheet review requires the uniform frame protocol")
        if uniform_review:
            selected, question, prior_notes, order = select_uniform_review(
                backend, audit, records, previous, score, sha256_json(manifest), joint_review=joint_review)
        else:
            selection = research_call(backend, [text(overview + "\nSelect six distinct pairs for visual review. "
                                                      "Include mistakes and correct comparisons across ads.")],
                                      {"pairs": {"type": "array", "items": {"type": "string"}},
                                       "question": {"type": "string"}}, audit, "research-select")
            selected = list(dict.fromkeys(key for key in selection.get("pairs", []) if key in records))[:6]
            if not selected:
                raise ValueError("Research model returned no known Dev pairs")
            question = selection["question"]
        context = text(f"Current Playbook:\n{previous}\nResearch question: {question}")
        content = [context]
        if uniform_review and prior_notes:
            content.append(text("Requested earlier Dev notebook entries:\n" + canonical_json(prior_notes)))
        review_evidence = []
        for pair in selected:
            row = records[pair]
            trial = trials[pair]
            observer = VideoObserver(trial, data, scratch / pair)
            example = [text(f"Dev example {pair}: {canonical_json(row)}")]
            if joint_review:
                sheets, stamps = uniform_review_sheets(observer, uniform["max_observation_frames"], sheet_layout)
                content.extend(example)
                if sheet_layout == "video":
                    content.append(text("Two sheets for this pair, in C1 then C2 order."))
                content.extend({"type": "image", "path": str(sheet)} for sheet in sheets)
                review_evidence.append({"pair": pair, **row, "timestamps_ms": stamps})
                continue
            stamps = {}
            for alias in ("C1", "C2"):
                if uniform_review:
                    frames = observer.fixed_overview(alias, uniform["max_observation_frames"] // len(trial["aliases"]))
                else:
                    duration = trial["aliases"][alias]["duration_ms"]
                    frames = observer(alias, [0, duration // 2], None)
                stamps[alias] = [frame["time_ms"] for frame in frames]
                for frame in frames:
                    example.extend((text(f"{alias} at {frame['time_ms']} ms"),
                                    {"type": "image", "path": frame["path"]}))
            if uniform_review:
                prompt = text("Record the visual evidence relevant to the research question, including "
                              "timestamps and differences between C1 and C2. Compare the pick with the label. "
                              "Explain a plausible error or a correct control, and what remains uncertain.")
                phase = f"research-review-{pair}"
                note = saved_research(audit, phase)
                if note is None:
                    note = research_call(backend, [context, *example, prompt], {"note": {"type": "string"}},
                                         audit, phase)
                content.extend((example[0], text(note["note"])))
                review_evidence.append({"pair": pair, **row, "correct": row["pick"] == row["winner"],
                                        "timestamps_ms": stamps, "note": note["note"]})
            else:
                content.extend(example)
        if joint_review:
            evidence = ("twelve timestamped video sheets across the six pairs" if sheet_layout == "video"
                        else "six timestamped pair sheets together")
        else:
            evidence = "pair reviews" if uniform_review else "frames"
        content.append(text(f"Use these {evidence} to explain the errors and counterexamples. Then give a complete "
                            "revised Markdown Playbook. Keep pair IDs, family IDs, numerical labels, and "
                            "observation procedures out of the Playbook."))
        phase = "research-joint-revise" if joint_review else "research-revise"
        revised = saved_research(audit, phase) if joint_review else None
        if revised is None:
            revised = research_call(backend, content, {"playbook": {"type": "string"},
                                                     "analysis": {"type": "string"}}, audit, phase)
    playbook = revised["playbook"].strip()
    if not playbook or len(playbook) > 24000 or len(playbook.encode()) > 65536:
        raise ValueError("Invalid research Playbook")
    result = {"playbook": playbook + "\n", "analysis": revised["analysis"], "reviewed_pairs": selected}
    if uniform_review:
        result.update(hypothesis=question, review_evidence=review_evidence,
                      read_rounds=list(prior_notes), dev_presentation_order=order)
    if joint_review:
        result["research_observation"] = ("joint-video-sheets-2fps" if sheet_layout == "video"
                                          else "joint-sheets-2fps")
    return result
