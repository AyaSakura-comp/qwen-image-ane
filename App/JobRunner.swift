import Foundation
import BackgroundTasks
import UIKit

/// Foreground state readable from the generation thread. iOS refuses GPU work from background apps (unless a
/// continued-processing task was granted the GPU resource: entitlement
/// com.apple.developer.background-tasks.continued-processing.gpu + request.requiredResources = .gpu), so the DiT
/// runs its steps ANE-only while the app is in the background (Options.gpuAllowed, polled per denoise step).
final class AppActivity {
    static let shared = AppActivity()
    private let lock = NSLock()
    private var fg = true
    var foreground: Bool { lock.lock(); defer { lock.unlock() }; return fg }
    private init() {
        let nc = NotificationCenter.default
        nc.addObserver(forName: UIApplication.didEnterBackgroundNotification, object: nil, queue: nil) { [weak self] _ in self?.set(false) }
        nc.addObserver(forName: UIApplication.willEnterForegroundNotification, object: nil, queue: nil) { [weak self] _ in self?.set(true) }
    }
    private func set(_ v: Bool) { lock.lock(); fg = v; lock.unlock() }
}

/// Long ANE jobs (prepare / generate) keep running when the user switches apps: on iOS 26+ they run inside a
/// BGContinuedProcessingTask (system progress UI, no suspension); otherwise on a plain thread.
final class BackgroundJob {
    private let task: AnyObject?
    private var lastUpdate = Date.distantPast
    private let lock = NSLock()
    private var _cancelled = false
    /// set when iOS ended the background task (not the user)
    var expired = false
    var cancelled: Bool {
        get { lock.lock(); defer { lock.unlock() }; return _cancelled }
        set { lock.lock(); _cancelled = newValue; lock.unlock() }
    }
    var isBackgroundTask: Bool { task != nil }

    init(task: AnyObject?) {
        self.task = task
        if #available(iOS 26.0, *), let t = task as? BGContinuedProcessingTask { t.progress.totalUnitCount = 1000 }
    }

    /// iOS ended the continued-processing task while the app was in the foreground: keep working without it
    /// (a foreground app is not suspended); only a backgrounded job has to stop.
    var detached = false

    func report(title: String, stage: String, fraction: Double) {
        guard !detached, #available(iOS 26.0, *), let t = task as? BGContinuedProcessingTask else { return }
        t.progress.completedUnitCount = Int64(max(0, min(1, fraction)) * 1000)
        if Date().timeIntervalSince(lastUpdate) > 1 {
            lastUpdate = Date()
            t.updateTitle(title, subtitle: stage)
        }
    }

    func finish(success: Bool) {
        guard !detached, #available(iOS 26.0, *), let t = task as? BGContinuedProcessingTask else { return }
        t.progress.completedUnitCount = t.progress.totalUnitCount
        t.setTaskCompleted(success: success)
    }
}

final class JobRunner {
    static let shared = JobRunner()
    static let idPrefix = "dev.ayasakura.qwenimage.job"

    /// Continued-processing handlers are registered per job (full identifier, matching the Info.plist wildcard).
    func register() {}

    static func thread(_ body: @escaping () -> Void) {
        let th = Thread(block: body)
        th.stackSize = 16 << 20
        th.qualityOfService = .userInitiated
        th.start()
    }

    /// Runs `work` on its own thread, inside a continued-processing task when the system allows it.
    /// onMode(true) = running as a background task.
    func start(title: String, subtitle: String, onMode: @escaping (Bool) -> Void, work: @escaping (BackgroundJob) -> Void) {
        if #available(iOS 26.0, *) {
            let id = Self.idPrefix + "." + UUID().uuidString
            _ = AppActivity.shared
            let registered = BGTaskScheduler.shared.register(forTaskWithIdentifier: id, using: nil) { task in
                guard let t = task as? BGContinuedProcessingTask else { task.setTaskCompleted(success: false); return }
                let job = BackgroundJob(task: t)
                t.expirationHandler = {
                    job.expired = true
                    if AppActivity.shared.foreground {
                        job.detached = true
                        t.setTaskCompleted(success: false)
                        print("QIMG continued-processing task expired in the foreground; continuing without it")
                    } else {
                        job.cancelled = true
                    }
                }
                onMode(true)
                JobRunner.thread { work(job) }
            }
            if registered {
                let req = BGContinuedProcessingTaskRequest(identifier: id, title: title, subtitle: subtitle)
                req.strategy = .fail
                do {
                    try BGTaskScheduler.shared.submit(req)
                    return
                } catch {
                    print("QIMG continued processing unavailable (\(error.localizedDescription)); running in the foreground")
                }
            } else {
                print("QIMG could not register \(id); running in the foreground")
            }
        }
        onMode(false)
        let job = BackgroundJob(task: nil)
        JobRunner.thread { work(job) }
    }
}
