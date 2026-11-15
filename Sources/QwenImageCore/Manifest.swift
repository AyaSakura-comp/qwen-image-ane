import Foundation

/// One tensor slot of a procedure: name + logical shape (fp16).
public struct TensorSpec {
    public let name: String
    public let shape: [Int]
    public var count: Int { shape.reduce(1, *) }
    public var bytes: Int { count * 2 }
}

public struct ProcSpec {
    public let name: String
    public let inputs: [TensorSpec]
    public let outputs: [TensorSpec]
}

public struct ProgramEntry {
    public let name: String
    public let mil: String
    public let bin: String?
    public let procs: [ProcSpec]
    public let weightBytes: Int
    /// {hex, weights_hash, per_file_hashes}: identifies the compiled program in aned's cache (computed on the Mac),
    /// so a compiled program loads without its weight file.
    public var hashes: [String: Any]? = nil
}

/// manifest.json of one converted stage (te_*, dit_*, vae_*): programs plus stage-specific settings.
public struct StageManifest {
    public let dir: URL
    public let programs: [String: ProgramEntry]
    public let raw: [String: Any]

    public init(dir: URL) throws {
        self.dir = dir
        let data = try Data(contentsOf: dir.appendingPathComponent("manifest.json"))
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw QIError.badModel("manifest.json in \(dir.lastPathComponent) is not an object")
        }
        raw = obj
        var progs: [String: ProgramEntry] = [:]
        for (k, v) in (obj["programs"] as? [String: Any]) ?? [:] {
            guard let e = v as? [String: Any] else { continue }
            progs[k] = try StageManifest.parseEntry(e)
        }
        programs = progs
    }

    static func parseSpecs(_ a: Any?) -> [TensorSpec] {
        ((a as? [Any]) ?? []).compactMap { item in
            guard let pair = item as? [Any], pair.count == 2, let n = pair[0] as? String, let s = pair[1] as? [Any] else { return nil }
            return TensorSpec(name: n, shape: s.compactMap { ($0 as? NSNumber)?.intValue })
        }
    }

    public static func parseEntry(_ e: [String: Any]) throws -> ProgramEntry {
        guard let name = e["name"] as? String, let mil = e["mil"] as? String else { throw QIError.badModel("program entry without name/mil") }
        let procs = ((e["procs"] as? [Any]) ?? []).compactMap { p -> ProcSpec? in
            guard let d = p as? [String: Any], let n = d["name"] as? String else { return nil }
            return ProcSpec(name: n, inputs: parseSpecs(d["inputs"]), outputs: parseSpecs(d["outputs"]))
        }
        return ProgramEntry(name: name, mil: mil, bin: e["bin"] as? String, procs: procs,
                            weightBytes: (e["weight_bytes"] as? NSNumber)?.intValue ?? 0,
                            hashes: e["ane_hashes"] as? [String: Any])
    }

    public func int(_ k: String) -> Int? { (raw[k] as? NSNumber)?.intValue }
    public func double(_ k: String) -> Double? { (raw[k] as? NSNumber)?.doubleValue }
    public func doubles(_ k: String) -> [Double] { ((raw[k] as? [Any]) ?? []).compactMap { ($0 as? NSNumber)?.doubleValue } }
    public func ints(_ k: String) -> [Int] { ((raw[k] as? [Any]) ?? []).compactMap { ($0 as? NSNumber)?.intValue } }
    public func dict(_ k: String) -> [String: Any] { (raw[k] as? [String: Any]) ?? [:] }
    public func entry(_ name: String) throws -> ProgramEntry {
        guard let e = programs[name] else { throw QIError.badModel("\(dir.lastPathComponent): no program \(name)") }
        return e
    }
}

public enum QIError: Error, LocalizedError {
    case badModel(String)
    case ane(String)
    case input(String)
    case gpu(String)
    public var errorDescription: String? {
        switch self {
        case .badModel(let s): return "model: \(s)"
        case .ane(let s): return "ANE: \(s)"
        case .input(let s): return s
        case .gpu(let s): return "GPU: \(s)"
        }
    }
}
