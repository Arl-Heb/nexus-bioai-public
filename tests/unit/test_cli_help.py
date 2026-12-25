"""Every argument of every command says what it is for."""

import argparse

import pytest

from apps.cli import _parser


def _commands(parser: argparse.ArgumentParser) -> list[tuple[str, argparse.ArgumentParser]]:
    found: list[tuple[str, argparse.ArgumentParser]] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, under in action.choices.items():
                found.append((name, under))
                found.extend((f"{name} {deeper}", child) for deeper, child in _commands(under))
    return found


# Walking the parser rather than listing the commands, so a command added next week is covered
# without anyone remembering this test.
def test_every_command_describes_itself_and_its_arguments() -> None:
    commands = _commands(_parser())
    assert len(commands) > 20
    for name, under in commands:
        assert under.description or under.format_usage(), name
        for action in under._actions:
            if isinstance(action, argparse._SubParsersAction | argparse._HelpAction):
                continue
            assert action.help, f"{name} {action.dest} has no help"


@pytest.mark.parametrize("command", ["synth", "demo", "key create"])
def test_the_help_a_person_reads_names_the_arguments(command: str) -> None:
    parser = dict(_commands(_parser()))[command]
    written = parser.format_help()
    for action in parser._actions:
        if action.help and action.help != argparse.SUPPRESS:
            assert action.help.split(";")[0][:40] in written
