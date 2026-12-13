import CryptoKit
import Foundation

/// Replaces only the small descriptor files of the downloaded INT8
/// text-condition model with a validated single-function variant.
///
/// The original multi-function package fails to load on the target
/// iPhone/iOS combination. The bundled files keep the `main` (32-token)
/// function only; the existing 261 MB `weights/weight.bin` is reused.
/// Patching is deliberately conservative: it runs only when every
/// existing file is either the known original or the known patched
/// version, and it rolls back if any replacement fails.
enum SingleFunctionTextConditionPatch {
    enum Result: Equatable {
        case patched
        case alreadyPatched
        case skipped(String)
        case failed(String)
    }

    private struct FileSpec {
        let name: String
        let originalSHA256: String
        let patchedSHA256: String
    }

    private static let files = [
        FileSpec(
            name: "model.mil",
            originalSHA256: "c2b2ef11861408ac5c851b63a9c1002791a38089fbc58d8ea7df860587b8e12a",
            patchedSHA256: "d7dfca86aff78f4b289726605764da6e23363aee59c9ec8b729a497db4d409b2"
        ),
        FileSpec(
            name: "metadata.json",
            originalSHA256: "3bad2d971aca8ae09aad551f327259dac9a519634f6409292cc77a0f073c2cbf",
            patchedSHA256: "a15ff7451f905a5646b0a24e6ccdf0a95bb3d7567e74c2f20c03b5f3c675c693"
        ),
        FileSpec(
            name: "coremldata.bin",
            originalSHA256: "813688e58d4e8f06b76499efca487ec80ab0557960d4a773e3ae3b23891919fa",
            patchedSHA256: "083ebbd0ef527832388f96919d1de5796ab84da499b544fabe4e81092c3f1d57"
        ),
    ]

    private static let expectedWeightBytes: UInt64 = 261_485_952
    private static let markerName = ".single-function-text-condition.json"
    private static let backupName = ".text-condition-single-function-backup"

    static func apply(to modelDirectory: URL) -> Result {
        let manager = FileManager.default
        let component = modelDirectory.appendingPathComponent("text-condition.mlmodelc", isDirectory: true)

        // Confirm this is exactly the INT8 bundle the patch was made from.
        guard let manifestData = try? Data(contentsOf: modelDirectory.appendingPathComponent("manifest.json")),
              let manifest = try? JSONSerialization.jsonObject(with: manifestData) as? [String: Any],
              manifest["weightFormat"] as? String == "int8",
              manifest["textTokenCapacity"] as? Int == 64 else {
            return .skipped("対象のINT8モデルではないため、単独形式への差し替えを行いませんでした。")
        }

        let weight = component.appendingPathComponent("weights/weight.bin")
        guard let attributes = try? manager.attributesOfItem(atPath: weight.path),
              attributes[.type] as? FileAttributeType == .typeRegular,
              (attributes[.size] as? NSNumber)?.uint64Value == expectedWeightBytes else {
            return .skipped("text-conditionの重みファイルが想定と違うため、差し替えを行いませんでした。")
        }

        var states: [String: Bool] = [:] // name -> already patched?
        for spec in files {
            let url = component.appendingPathComponent(spec.name)
            guard let data = try? Data(contentsOf: url) else {
                return .skipped("\(spec.name) を読めないため、差し替えを行いませんでした。")
            }
            switch sha256(data) {
            case spec.originalSHA256:
                states[spec.name] = false
            case spec.patchedSHA256:
                states[spec.name] = true
            default:
                return .skipped("\(spec.name) が想定と違う内容のため、差し替えを行いませんでした。")
            }
        }
        if states.values.allSatisfy({ $0 }) {
            return .alreadyPatched
        }

        // Decode and verify every bundled replacement before touching the model.
        var replacements: [String: Data] = [:]
        for spec in files {
            guard let resource = Bundle.main.url(
                    forResource: spec.name,
                    withExtension: "b64",
                    subdirectory: "SingleFunctionTextCondition"),
                  let encoded = try? String(contentsOf: resource, encoding: .utf8),
                  let data = Data(base64Encoded: encoded.filter { !$0.isWhitespace }),
                  sha256(data) == spec.patchedSHA256 else {
                return .failed("同梱した単独形式ファイルを確認できないため、モデルは変更していません。")
            }
            replacements[spec.name] = data
        }

        let backup = modelDirectory.appendingPathComponent(backupName, isDirectory: true)
        do {
            try manager.createDirectory(at: backup, withIntermediateDirectories: true)
            // Keep pristine originals once; never overwrite an existing backup.
            for spec in files where states[spec.name] == false {
                let saved = backup.appendingPathComponent(spec.name)
                if !manager.fileExists(atPath: saved.path) {
                    try manager.copyItem(at: component.appendingPathComponent(spec.name), to: saved)
                }
            }
        } catch {
            return .failed("元のファイルを退避できないため、モデルは変更していません。")
        }

        var replaced: [FileSpec] = []
        do {
            for spec in files where states[spec.name] == false {
                guard let data = replacements[spec.name] else { continue }
                let destination = component.appendingPathComponent(spec.name)
                let temporary = component.appendingPathComponent(".\(spec.name).single-function-\(UUID().uuidString)")
                try data.write(to: temporary, options: .atomic)
                _ = try manager.replaceItemAt(destination, withItemAt: temporary)
                replaced.append(spec)
            }
            let marker: [String: Any] = [
                "variant": "int8",
                "function": "main",
                "files": files.map(\.name),
            ]
            let markerData = try JSONSerialization.data(withJSONObject: marker, options: [.sortedKeys])
            try markerData.write(to: modelDirectory.appendingPathComponent(markerName), options: .atomic)
            return .patched
        } catch {
            // Roll back any file already replaced so the model is never mixed.
            for spec in replaced {
                let saved = backup.appendingPathComponent(spec.name)
                let destination = component.appendingPathComponent(spec.name)
                if let data = try? Data(contentsOf: saved) {
                    try? data.write(to: destination, options: .atomic)
                }
            }
            return .failed("単独形式への差し替えに失敗したため、元のファイルへ戻しました。")
        }
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
