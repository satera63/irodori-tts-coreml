// macOS上での検証: 元モデル(main関数指定)と単独形式モデル(functionNameなし)を
// 同じ入力で推論し、出力が一致するか確認する。
// 使い方: swift validate_single_function.swift <original.mlmodelc> <single.mlmodelc>
import CoreML
import Foundation

func makeInput() throws -> MLFeatureProvider {
    let emb = try MLMultiArray(shape: [1, 32, 768], dataType: .float16)
    for i in 0..<emb.count {
        emb[i] = NSNumber(value: Float(sin(Double(i) * 0.001)) * 0.1)
    }
    let mask = try MLMultiArray(shape: [1, 32], dataType: .float16)
    for i in 0..<32 { mask[i] = NSNumber(value: i < 10 ? 1.0 : 0.0) }
    return try MLDictionaryFeatureProvider(dictionary: [
        "embeddings": MLFeatureValue(multiArray: emb),
        "mask": MLFeatureValue(multiArray: mask),
    ])
}

func run(_ path: String, function: String?) throws -> [String: MLMultiArray] {
    let config = MLModelConfiguration()
    config.computeUnits = .cpuOnly
    if let function { config.functionName = function }
    let model = try MLModel(contentsOf: URL(fileURLWithPath: path), configuration: config)
    print("loaded \(path) function=\(function ?? "nil") inputs=\(model.modelDescription.inputDescriptionsByName.keys.sorted())")
    let out = try model.prediction(from: makeInput())
    var result: [String: MLMultiArray] = [:]
    for name in out.featureNames {
        if let arr = out.featureValue(for: name)?.multiArrayValue { result[name] = arr }
    }
    return result
}

let args = CommandLine.arguments
guard args.count == 3 else {
    print("usage: swift validate_single_function.swift <original.mlmodelc> <single.mlmodelc>")
    exit(2)
}
do {
    let orig = try run(args[1], function: "main")
    let single = try run(args[2], function: nil)
    var ok = true
    for name in orig.keys.sorted() {
        guard let a = orig[name], let b = single[name], a.count == b.count else {
            print("\(name): shape/count mismatch"); ok = false; continue
        }
        var maxDiff = 0.0
        for i in 0..<a.count {
            maxDiff = max(maxDiff, abs(a[i].doubleValue - b[i].doubleValue))
        }
        print("\(name): count=\(a.count) maxDiff=\(maxDiff)")
        if maxDiff > 0.01 { ok = false }
    }
    print(ok ? "VALIDATION OK" : "VALIDATION FAILED")
    exit(ok ? 0 : 1)
} catch {
    print("ERROR: \(error)")
    exit(1)
}
