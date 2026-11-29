#import "include/shim.h"

BOOL chime_objc_try(void (NS_NOESCAPE ^block)(void), NSError * _Nullable * _Nullable outError) {
    @try {
        block();
        return YES;
    } @catch (NSException *exception) {
        if (outError != NULL) {
            NSString *reason = exception.reason.length > 0 ? exception.reason : exception.name;
            *outError = [NSError errorWithDomain:@"ChimeObjCException"
                                            code:1
                                        userInfo:@{
                                            NSLocalizedDescriptionKey: reason ?: @"Objective-C exception",
                                            @"NSExceptionName": exception.name ?: @"NSException"
                                        }];
        }
        return NO;
    }
}
