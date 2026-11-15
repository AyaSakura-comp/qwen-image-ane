#import <Foundation/Foundation.h>
#import <objc/message.h>
#import <dlfcn.h>
int main() {
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    Class M = NSClassFromString(@"_ANEQoSMapper");
    const char *n[] = {"aneBackgroundTaskQoS","aneUtilityTaskQoS","aneDefaultTaskQoS","aneUserInitiatedTaskQoS","aneUserInteractiveTaskQoS","aneRealTimeTaskQoS","realTimeQueueIndex","realTimeProgramPriority"};
    for (int i = 0; i < 8; i++) printf("%s = %u\n", n[i], ((unsigned(*)(Class, SEL))objc_msgSend)(M, sel_registerName(n[i])));
    for (unsigned q = 0; q <= 40; q++) printf("qos %u -> queue %u prio %u\n", q, ((unsigned(*)(Class, SEL, unsigned))objc_msgSend)(M, @selector(queueIndexForQoS:), q), ((unsigned(*)(Class, SEL, unsigned))objc_msgSend)(M, @selector(programPriorityForQoS:), q));
}
