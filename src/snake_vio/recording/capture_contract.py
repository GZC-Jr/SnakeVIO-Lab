"""A smoke/repeat must use the same actual model, sensors and motion recipe."""
import hashlib
import json


def capture_contract(config):
    return {key: config[key] for key in ('sequence_id','robot','sensors','simulation','motion','scene','validation')}


def contract_sha256(config):
    return hashlib.sha256(json.dumps(capture_contract(config),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
