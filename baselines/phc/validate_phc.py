"""Score a PHC checkpoint (own reward or our reward) with the benchmark evaluator.

Same arguments as rl/validation/validate.py. The controller settings come from the checkpoint's manifest.
"""
import phc_validation

if __name__ == '__main__':
    import env_phc_implicit
    phc_validation.install(env_phc_implicit.PHCImplEnv).main()
