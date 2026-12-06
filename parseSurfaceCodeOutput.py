import json
import os

def write_results(path, data):
    """Save ``data`` (a dict of plain Python values) as JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {path}")

def formatJSONContent(res:dict, forJSON:dict, circuitNames:list):
    for i in range(len(res)):
        circuitResult = {}
        circuitResult["dataQubitCounts"] = res[i].data.result.get_counts()
        circuitResult["xSyndromeCounts"] = res[i].data.xsym_round_0.get_counts()
        circuitResult["zSyndromeCounts"] = res[i].data.zsym_round_0.get_counts()

        dataBits = res[i].data.result.get_bitstrings()
        xSynBits = res[i].data.xsym_round_0.get_bitstrings()
        zSynBits = res[i].data.zsym_round_0.get_bitstrings()

        bitStrings = []
        for j in range(len(dataBits)):
            bitStrings.append(dataBits[j] + " " + xSynBits[j] +" "+ zSynBits[j])
        circuitResult["fullBitStrings"] = bitStrings

        forJSON[circuitNames[i]] = circuitResult
