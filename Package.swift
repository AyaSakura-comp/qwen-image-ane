// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "QwenImageANE",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "QwenImageCore", targets: ["QwenImageCore"]),
        .library(name: "GemmaPrompt", targets: ["GemmaPrompt"]),
        .executable(name: "qimg", targets: ["qimg"]),
    ],
    targets: [
        .target(
            name: "ANERuntime",
            path: "Sources/ANERuntime",
            publicHeadersPath: "include",
            cSettings: [.unsafeFlags(["-fobjc-arc"])],
            linkerSettings: [.linkedFramework("IOSurface"), .linkedFramework("Foundation")]
        ),
        .target(
            name: "QwenImageCore",
            dependencies: ["ANERuntime"],
            path: "Sources/QwenImageCore",
            linkerSettings: [.linkedFramework("Accelerate"), .linkedFramework("Metal"),
                             .linkedFramework("MetalPerformanceShaders"), .linkedFramework("MetalPerformanceShadersGraph")]
        ),
        // Gemma 4 E2B on the ANE (engine from komorebi-ios) as the prompt enhancer
        .target(
            name: "GemmaANERuntime",
            path: "Sources/GemmaANERuntime",
            publicHeadersPath: "include",
            linkerSettings: [.linkedFramework("IOSurface"), .linkedFramework("Foundation")]
        ),
        .target(
            name: "GemmaPrompt",
            dependencies: ["GemmaANERuntime"],
            path: "Sources/GemmaPrompt",
            linkerSettings: [.linkedFramework("Accelerate")]
        ),
        .executableTarget(
            name: "qimg",
            dependencies: ["QwenImageCore", "GemmaPrompt"],
            path: "Sources/qimg"
        ),
    ]
)
