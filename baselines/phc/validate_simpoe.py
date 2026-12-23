"""Score a SimPoE checkpoint with the benchmark evaluator. Same arguments as rl/validation/validate.py."""
import phc_validation

if __name__ == '__main__':
    import env_simpoe
    phc_validation.install(env_simpoe.SimPoEEnv).main()
