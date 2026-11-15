// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "QwenImageANE",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "QwenImageCore", targets: ["QwenImageCore"]),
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
        .executableTarget(
            name: "qimg",
            dependencies: ["QwenImageCore"],
            path: "Sources/qimg"
        ),
    ]
)
