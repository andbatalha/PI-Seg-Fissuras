"""Cracks-4K command-line menu."""
import argparse

from src import experiment_runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--final-validation', action='store_true',
                        help='Executar o protocolo fixo FINAL_VALIDATION apos confirmacao.')
    if parser.parse_args().final_validation:
        from src.final_validation import run
        try:
            run(experiment_runner)
        except (OSError, ValueError) as exc:
            parser.exit(1, f'{exc}\n')
    else:
        experiment_runner.run_menu()


if __name__ == '__main__':
    main()
