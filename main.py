from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import copy
import hashlib
import json
import math
import re

app = FastAPI()

DAG = [
    "verify_data",
    "prepare",
    "train",
    "evaluate",
    "register",
    "publish",
]

INPUT_NAMES = [
    "generation",
    "checksum",
    "canonicalData",
    "prepareCode",
    "prepareConfig",
    "trainCode",
    "trainConfig",
    "runtime",
    "evaluateCode",
    "evaluateConfig",
    "schemaDigest",
    "publishConfig",
]

MAX_SAFE_INTEGER = 9007199254740991

STATUS_VALUES = {
    "started",
    "succeeded",
    "retryable_failed",
    "terminal_failed",
}

REASON_ORDER = {
    "CACHE_HIT": 0,
    "CACHE_MISS": 1,
    "RETRYABLE_FAILURE": 2,
    "RUNNING": 3,
    "TERMINAL_FAILURE": 4,
    "UPSTREAM_TERMINAL": 5,
    "UPSTREAM_PENDING": 6,
}


def compact(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def content_key(values):
    return sha256_text(compact(values))


def valid_string(value):
    return isinstance(value, str) and len(value) > 0


def valid_safe_positive_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 < value <= MAX_SAFE_INTEGER
    )


def valid_digest(value):
    return valid_string(value)


def empty_node_state():
    return {
        "status": None,
        "attempt": None,
        "artifactDigest": None,
        "eventId": None,
    }


def new_session():
    return {
        "revision": None,
        "inputs": None,
        "keys": {node: None for node in DAG},
        "states": {node: empty_node_state() for node in DAG},
        "cache": {node: {} for node in DAG},
        "events": {},
    }


SESSIONS = {}


def validate_request(body):
    if not isinstance(body, dict):
        return False

    if not valid_string(body.get("session")):
        return False

    if not valid_safe_positive_int(body.get("revision")):
        return False

    inputs = body.get("inputs")
    events = body.get("events")

    if not isinstance(inputs, dict):
        return False

    if not isinstance(events, list):
        return False

    for name in INPUT_NAMES:
        if not valid_string(inputs.get(name)):
            return False

    return True


def validate_event(event):
    if not isinstance(event, dict):
        return False

    required = [
        "eventId",
        "revision",
        "node",
        "attempt",
        "status",
        "key",
        "artifactDigest",
        "receiptId",
    ]

    if list(event.keys()) != required:
        return False

    if not valid_string(event["eventId"]):
        return False

    if not valid_safe_positive_int(event["revision"]):
        return False

    if event["node"] not in DAG:
        return False

    if not valid_safe_positive_int(event["attempt"]):
        return False

    if event["status"] not in STATUS_VALUES:
        return False

    if not valid_string(event["key"]):
        return False

    if event["status"] == "succeeded":
        if not valid_digest(event["artifactDigest"]):
            return False
    else:
        if event["artifactDigest"] is not None:
            return False

    if event["node"] in ("register", "publish"):
        if event["status"] == "succeeded":
            expected = f"receipt:{event['node']}:{event['key']}"
            if event["receiptId"] != expected:
                return False
        else:
            if event["receiptId"] is not None:
                return False
    else:
        if event["receiptId"] is not None:
            return False

    return True


def compute_keys(inputs, states):
    keys = {}

    keys["verify_data"] = content_key([
        inputs["generation"],
        inputs["checksum"],
    ])

    parent = states["verify_data"]["artifactDigest"]

    if parent:
        keys["prepare"] = content_key([
            inputs["canonicalData"],
            inputs["prepareCode"],
            inputs["prepareConfig"],
        ])
    else:
        keys["prepare"] = None

    parent = states["prepare"]["artifactDigest"]

    if parent:
        keys["train"] = content_key([
            parent,
            inputs["trainCode"],
            inputs["trainConfig"],
            inputs["runtime"],
        ])
    else:
        keys["train"] = None

    parent = states["train"]["artifactDigest"]

    if parent:
        keys["evaluate"] = content_key([
            parent,
            inputs["canonicalData"],
            inputs["evaluateCode"],
            inputs["evaluateConfig"],
        ])
    else:
        keys["evaluate"] = None

    parent = states["evaluate"]["artifactDigest"]

    if parent:
        keys["register"] = content_key([
            parent,
            inputs["schemaDigest"],
        ])
    else:
        keys["register"] = None

    parent = states["register"]["artifactDigest"]

    if parent:
        keys["publish"] = content_key([
            parent,
            inputs["publishConfig"],
        ])
    else:
        keys["publish"] = None

    return keys


def recompute_keys(state):
    inputs = state["inputs"]

    # verify_data never depends on a parent.
    state["keys"]["verify_data"] = content_key([
        inputs["generation"],
        inputs["checksum"],
    ])

    for i in range(1, len(DAG)):
        node = DAG[i]
        parent = DAG[i - 1]
        parent_artifact = state["states"][parent]["artifactDigest"]

        if not parent_artifact:
            state["keys"][node] = None
            continue

        if node == "prepare":
            state["keys"][node] = content_key([
                inputs["canonicalData"],
                inputs["prepareCode"],
                inputs["prepareConfig"],
            ])

        elif node == "train":
            state["keys"][node] = content_key([
                parent_artifact,
                inputs["trainCode"],
                inputs["trainConfig"],
                inputs["runtime"],
            ])

        elif node == "evaluate":
            state["keys"][node] = content_key([
                parent_artifact,
                inputs["canonicalData"],
                inputs["evaluateCode"],
                inputs["evaluateConfig"],
            ])

        elif node == "register":
            state["keys"][node] = content_key([
                parent_artifact,
                inputs["schemaDigest"],
            ])

        elif node == "publish":
            state["keys"][node] = content_key([
                parent_artifact,
                inputs["publishConfig"],
            ])


def dependency_digests(state, node):
    inputs = state["inputs"]

    if node == "verify_data":
        data = {
            "generation": inputs["generation"],
            "checksum": inputs["checksum"],
        }

    elif node == "prepare":
        data = {
            "canonicalData": inputs["canonicalData"],
            "prepareCode": inputs["prepareCode"],
            "prepareConfig": inputs["prepareConfig"],
        }

    elif node == "train":
        data = {
            "prepareArtifact": state["states"]["prepare"]["artifactDigest"],
            "trainCode": inputs["trainCode"],
            "trainConfig": inputs["trainConfig"],
            "runtime": inputs["runtime"],
        }

    elif node == "evaluate":
        data = {
            "trainArtifact": state["states"]["train"]["artifactDigest"],
            "canonicalData": inputs["canonicalData"],
            "evaluateCode": inputs["evaluateCode"],
            "evaluateConfig": inputs["evaluateConfig"],
        }

    elif node == "register":
        data = {
            "evaluateArtifact": state["states"]["evaluate"]["artifactDigest"],
            "schemaDigest": inputs["schemaDigest"],
        }

    else:
        data = {
            "registerArtifact": state["states"]["register"]["artifactDigest"],
            "publishConfig": inputs["publishConfig"],
        }

    data["cacheKey"] = state["keys"][node]
    return data


def is_cached(state, node):
    key = state["keys"][node]

    if key is None:
        return False

    return key in state["cache"][node]


def cache_event(state, node):
    key = state["keys"][node]

    if key is None:
        return None

    return state["cache"][node].get(key)


def reset_current_state_for_new_revision(state):
    state["states"] = {
        node: empty_node_state()
        for node in DAG
    }

    state["keys"] = {
        node: None
        for node in DAG
    }


def apply_success_to_cache(state, node, event):
    key = event["key"]

    if key not in state["cache"][node]:
        state["cache"][node][key] = {
            "artifactDigest": event["artifactDigest"],
            "eventId": event["eventId"],
        }
        return True

    existing = state["cache"][node][key]

    if existing["artifactDigest"] != event["artifactDigest"]:
        raise ValueError("EVIDENCE_CONFLICT")

    return False


def handle_event(state, event):
    node = event["node"]
    incoming_status = event["status"]
    incoming_attempt = event["attempt"]

    current_key = state["keys"].get(node)

    # Wrong revision/node/key is ignored.
    if event["revision"] != state["revision"]:
        return "ignored"

    if current_key is None or event["key"] != current_key:
        return "ignored"

    # Parent must be reusable.
    index = DAG.index(node)

    if index > 0:
        parent = DAG[index - 1]
        if state["states"][parent]["artifactDigest"] is None:
            return "ignored"

    current = state["states"][node]
    current_status = current["status"]

    # Cached immutable success.
    cached = cache_event(state, node)

    if cached is not None:
        if incoming_status == "succeeded":
            if incoming_attempt >= 1:
                if cached["artifactDigest"] != event["artifactDigest"]:
                    raise ValueError("EVIDENCE_CONFLICT")

                if current_status == "succeeded":
                    return "ignored"

                # Same immutable evidence can establish current state.
                current.update({
                    "status": "succeeded",
                    "attempt": incoming_attempt,
                    "artifactDigest": cached["artifactDigest"],
                    "eventId": cached["eventId"],
                })
                return "accepted"

        raise ValueError("STATUS_CONFLICT")

    # No current state.
    if current_status is None:
        if incoming_status == "started" and incoming_attempt == 1:
            current.update({
                "status": "started",
                "attempt": 1,
                "artifactDigest": None,
                "eventId": event["eventId"],
            })
            return "accepted"

        # Completion or attempt > 1 without a start is ignored.
        return "ignored"

    # Started -> completion at same attempt.
    if current_status == "started":
        if (
            incoming_status in {
                "succeeded",
                "retryable_failed",
                "terminal_failed",
            }
            and incoming_attempt == current["attempt"]
        ):
            if incoming_status == "succeeded":
                apply_success_to_cache(state, node, event)
                current.update({
                    "status": "succeeded",
                    "attempt": incoming_attempt,
                    "artifactDigest": event["artifactDigest"],
                    "eventId": event["eventId"],
                })
            else:
                current.update({
                    "status": incoming_status,
                    "attempt": incoming_attempt,
                    "artifactDigest": None,
                    "eventId": event["eventId"],
                })

            return "accepted"

        if incoming_attempt < current["attempt"]:
            return "ignored"

        raise ValueError("STATUS_CONFLICT")

    # Retryable failure -> next attempt start.
    if current_status == "retryable_failed":
        if (
            incoming_status == "started"
            and incoming_attempt == current["attempt"] + 1
        ):
            current.update({
                "status": "started",
                "attempt": incoming_attempt,
                "artifactDigest": None,
                "eventId": event["eventId"],
            })
            return "accepted"

        if incoming_attempt < current["attempt"]:
            return "ignored"

        raise ValueError("STATUS_CONFLICT")

    # Successful state is immutable.
    if current_status == "succeeded":
        if incoming_status == "succeeded":
            if current["artifactDigest"] != event["artifactDigest"]:
                raise ValueError("EVIDENCE_CONFLICT")
            raise ValueError("STATUS_CONFLICT")

        raise ValueError("STATUS_CONFLICT")

    # Terminal failure is immutable.
    if current_status == "terminal_failed":
        raise ValueError("STATUS_CONFLICT")

    return "ignored"


def node_response(state, node):
    key = state["keys"][node]
    current = state["states"][node]
    cached = cache_event(state, node)

    if cached is not None:
        return {
            "node": node,
            "action": "reuse",
            "reasonCodes": ["CACHE_HIT"],
            "dependencyDigests": dependency_digests(state, node),
            "triggeringEventIds": [cached["eventId"]],
        }

    if current["status"] == "terminal_failed":
        return {
            "node": node,
            "action": "block",
            "reasonCodes": ["TERMINAL_FAILURE"],
            "dependencyDigests": dependency_digests(state, node),
            "triggeringEventIds": [current["eventId"]],
        }

    if current["status"] == "started":
        return {
            "node": node,
            "action": "block",
            "reasonCodes": ["RUNNING"],
            "dependencyDigests": dependency_digests(state, node),
            "triggeringEventIds": [current["eventId"]],
        }

    if current["status"] == "retryable_failed":
        return {
            "node": node,
            "action": "rerun",
            "reasonCodes": ["RETRYABLE_FAILURE"],
            "dependencyDigests": dependency_digests(state, node),
            "triggeringEventIds": [current["eventId"]],
        }

    if key is None:
        parent = DAG[DAG.index(node) - 1]

        if state["states"][parent]["status"] == "terminal_failed":
            return {
                "node": node,
                "action": "block",
                "reasonCodes": ["UPSTREAM_TERMINAL"],
                "dependencyDigests": dependency_digests(state, node),
                "triggeringEventIds": [
                    state["states"][parent]["eventId"]
                ],
            }

        return {
            "node": node,
            "action": "block",
            "reasonCodes": ["UPSTREAM_PENDING"],
            "dependencyDigests": dependency_digests(state, node),
            "triggeringEventIds": [],
        }

    return {
        "node": node,
        "action": "rerun",
        "reasonCodes": ["CACHE_MISS"],
        "dependencyDigests": dependency_digests(state, node),
        "triggeringEventIds": [],
    }


@app.post("/pipeline")
async def pipeline(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_REQUEST"},
        )

    if not validate_request(body):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_REQUEST"},
        )

    session_id = body["session"]
    revision = body["revision"]
    inputs = body["inputs"]
    events = body["events"]

    if session_id not in SESSIONS:
        SESSIONS[session_id] = new_session()

    original = SESSIONS[session_id]

    # Work on a deep copy so a 409 can roll back the entire batch.
    working = copy.deepcopy(original)

    # Revision handling.
    if working["revision"] is None:
        working["revision"] = revision
        working["inputs"] = copy.deepcopy(inputs)
        recompute_keys(working)

    elif revision < working["revision"]:
        # Older revision request is not allowed to replace state.
        # Well-formed older events are ignored, but input conflict rules
        # still require the same request revision to be handled safely.
        for event in events:
            if not validate_event(event):
                return JSONResponse(
                    status_code=409,
                    content={"error": "INVALID_EVENT"},
                )

        accepted = []
        ignored = [e["eventId"] for e in events]
        return {
            "revision": working["revision"],
            "acceptedEventIds": accepted,
            "ignoredEventIds": ignored,
            "nodes": [
                node_response(working, node)
                for node in DAG
            ],
        }

    elif revision == working["revision"]:
        if compact(inputs) != compact(working["inputs"]):
            return JSONResponse(
                status_code=409,
                content={"error": "REVISION_CONFLICT"},
            )

    else:
        # New revision replaces inputs and clears attempt/terminal state,
        # while successful cache entries remain.
        working["revision"] = revision
        working["inputs"] = copy.deepcopy(inputs)
        reset_current_state_for_new_revision(working)
        recompute_keys(working)

    accepted_ids = []
    ignored_ids = []

    for event in events:
        if not validate_event(event):
            return JSONResponse(
                status_code=409,
                content={"error": "INVALID_EVENT"},
            )

        event_id = event["eventId"]

        # Exact replay by event ID.
        if event_id in working["events"]:
            existing = working["events"][event_id]

            if compact(existing) != compact(event):
                return JSONResponse(
                    status_code=409,
                    content={"error": "EVENT_ID_CONFLICT"},
                )

            ignored_ids.append(event_id)
            continue

        try:
            result = handle_event(working, event)
        except ValueError as exc:
            return JSONResponse(
                status_code=409,
                content={"error": str(exc)},
            )

        if result == "accepted":
            accepted_ids.append(event_id)
            working["events"][event_id] = copy.deepcopy(event)

            # Successful evidence is permanently cached.
            if event["status"] == "succeeded":
                key = event["key"]
                node = event["node"]

                if key not in working["cache"][node]:
                    working["cache"][node][key] = {
                        "artifactDigest": event["artifactDigest"],
                        "eventId": event["eventId"],
                    }

        else:
            ignored_ids.append(event_id)

    # Keys may change as upstream artifacts become available.
    recompute_keys(working)

    SESSIONS[session_id] = working

    return {
        "revision": working["revision"],
        "acceptedEventIds": accepted_ids,
        "ignoredEventIds": ignored_ids,
        "nodes": [
            node_response(working, node)
            for node in DAG
        ],
    }
