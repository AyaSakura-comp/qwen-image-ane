import Foundation

/// Qwen2 byte-level BPE tokenizer read from a Hugging Face tokenizer.json (NFC, regex split, GPT-2 byte map, merges).
public final class QwenTokenizer {
    private var vocab: [String: Int32] = [:]
    private var ranks: [String: Int] = [:]
    private var special: [(String, Int32)] = []
    private let byteMap: [Character]
    private let regex: NSRegularExpression
    private var cache: [String: [Int32]] = [:]

    public init(url: URL) throws {
        let data = try Data(contentsOf: url)
        guard let j = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = j["model"] as? [String: Any],
              let v = model["vocab"] as? [String: Any],
              let merges = model["merges"] as? [Any] else { throw QIError.badModel("tokenizer.json: unexpected format") }
        vocab.reserveCapacity(v.count)
        for (k, id) in v { vocab[k] = Int32((id as? NSNumber)?.intValue ?? 0) }
        ranks.reserveCapacity(merges.count)
        for (i, m) in merges.enumerated() {
            if let pair = m as? [String], pair.count == 2 { ranks[pair[0] + "\u{1}" + pair[1]] = i }
            else if let s = m as? String { ranks[s.replacingOccurrences(of: " ", with: "\u{1}")] = i }
        }
        for a in (j["added_tokens"] as? [Any]) ?? [] {
            if let d = a as? [String: Any], let c = d["content"] as? String, let id = (d["id"] as? NSNumber)?.int32Value {
                special.append((c, id)); vocab[c] = id
            }
        }
        special.sort { $0.0.count > $1.0.count }
        // GPT-2 bytes_to_unicode
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) { bs.append(b); cs.append(256 + n); n += 1 }
        var map = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) { map[b] = Character(Unicode.Scalar(UInt32(c))!) }
        byteMap = map
        regex = try NSRegularExpression(pattern:
            "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
    }

    public func id(_ token: String) -> Int32? { vocab[token] }

    public func encode(_ text: String) -> [Int32] {
        var out: [Int32] = []
        var rest = Substring(text)
        while !rest.isEmpty {
            // earliest special token occurrence
            var best: (Range<Substring.Index>, Int32)? = nil
            for (s, id) in special {
                if let r = rest.range(of: s), best == nil || r.lowerBound < best!.0.lowerBound { best = (r, id) }
            }
            guard let (r, id) = best else { out += encodeOrdinary(String(rest)); break }
            if r.lowerBound > rest.startIndex { out += encodeOrdinary(String(rest[rest.startIndex..<r.lowerBound])) }
            out.append(id)
            rest = rest[r.upperBound...]
        }
        return out
    }

    private func encodeOrdinary(_ text: String) -> [Int32] {
        let t = text.precomposedStringWithCanonicalMapping as NSString
        var out: [Int32] = []
        for m in regex.matches(in: t as String, range: NSRange(location: 0, length: t.length)) {
            let piece = t.substring(with: m.range)
            if let c = cache[piece] { out += c; continue }
            let mapped = String(piece.utf8.map { byteMap[Int($0)] })
            let ids = bpe(mapped).map { vocab[$0] ?? 0 }
            cache[piece] = ids
            out += ids
        }
        return out
    }

    private func bpe(_ word: String) -> [String] {
        var parts = word.map { String($0) }
        guard parts.count > 1 else { return parts }
        while true {
            var bestRank = Int.max, bestI = -1
            for i in 0..<(parts.count - 1) {
                if let r = ranks[parts[i] + "\u{1}" + parts[i + 1]], r < bestRank { bestRank = r; bestI = i }
            }
            if bestI < 0 { break }
            let a = parts[bestI], b = parts[bestI + 1]
            var merged: [String] = []
            merged.reserveCapacity(parts.count)
            var i = 0
            while i < parts.count {
                if i < parts.count - 1 && parts[i] == a && parts[i + 1] == b { merged.append(a + b); i += 2 }
                else { merged.append(parts[i]); i += 1 }
            }
            parts = merged
            if parts.count == 1 { break }
        }
        return parts
    }
}
