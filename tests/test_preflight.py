"""`pitchiq/cli/preflight.py`: the checks process_match makes in its first seconds."""

from __future__ import annotations

import pytest

from pitchiq.cli import preflight as pf

MIN = 60.0


def test_woodbridge_halves_pass():
    # halves.json's wb: 12:50-55:15 and 66:00-111:00, in a 126-minute video
    assert pf.halves_problems([(770.0, 3315.0), (3960.0, 6660.0)], 126 * MIN) == []


def test_a_75_minute_half_is_named():
    # nb's H2 guess (55:00-130:00) took in stoppages or overtime
    found = pf.halves_problems([(125.0, 2625.0), (3300.0, 7800.0)])
    assert len(found) == 1 and found[0].startswith('half 2 is 75 min long')


def test_a_missing_break_and_a_half_past_the_video_end():
    found = pf.halves_problems([(0.0, 42 * MIN), (43 * MIN, 85 * MIN)], 80 * MIN)
    assert [f.split(' ')[1] for f in found] == ['break', '2']


def test_one_half_is_one_problem():
    assert pf.halves_problems([(0.0, 42 * MIN)]) == ['1 half found; a game has two']


def test_pipeline_processes_are_told_from_others():
    assert pf._is_run(['C:/x/python.exe', '-m', 'pitchiq.balltrack.half', 'wb1', '1', '2'])
    assert pf._is_run(['python.exe', '-W', 'ignore', '-m', 'pitchiq', 'process_match', 'v.mp4'])
    assert not pf._is_run(['python.exe', '-m', 'pytest', 'tests'])
    assert not pf._is_run(['notepad.exe', 'process_match.py'])  # an editor on the file


def test_the_disk_check_names_the_drive_and_the_need(tmp_path):
    assert pf.disk_problems(0, tmp_path) == []
    (msg,) = pf.disk_problems(10**9, tmp_path)
    assert 'GB free and this run needs about 1000000000 GB' in msg


@pytest.mark.skipif(not pf.FIT.is_dir(), reason='not the pipeline PC (no PitchIQ-data)')
def test_every_fixed_input_is_on_this_pc():
    assert [p for p in pf.missing_inputs() if 'missing' in p] == []


@pytest.mark.parametrize(
    'free, refused', [(30, False), (23, False), (20, True), (8, True), (4, True)]
)
def test_too_little_commit_for_a_pass_is_said_before_anything_starts(monkeypatch, free, refused):
    monkeypatch.setattr(pf, 'free_commit_gb', lambda: float(free))
    monkeypatch.setattr(pf, 'page_file', lambda: 'fixed')
    found = pf.commit_problems()
    assert bool(found) == refused
    if refused:
        assert f'only {free:.1f} GB of commit' in found[0]
        assert 'about 22.5 GB' in found[0]
        assert 'Close programs or restart the PC' in found[0]


def test_an_unreadable_commit_refuses_nothing(monkeypatch):
    monkeypatch.setattr(pf, 'free_commit_gb', lambda: None)
    assert pf.commit_problems() == []


def test_commit_is_looked_at_only_while_a_pass_is_to_run(monkeypatch):
    # fullmatch2 went through from 4.4 GB of free commit with both passes done
    monkeypatch.setattr(pf, 'free_commit_gb', lambda: 4.4)
    monkeypatch.setattr(pf, 'page_file', lambda: 'fixed')
    for name in ('missing_inputs', 'other_runs'):
        monkeypatch.setattr(pf, name, lambda: [])
    monkeypatch.setattr(pf, 'disk_problems', lambda need_gb: [])
    assert pf.problems(dict(disk_gb=5, commit=False)) == []
    assert len(pf.problems(dict(disk_gb=45, commit=True))) == 1


def test_the_sizes_of_the_start_are_constants_of_their_own(monkeypatch):
    sizes = (pf.PASS_COMMIT_GB, pf.PANO_COMMIT_GB, pf.CHAIN_COMMIT_GB, pf.START_KEEP_GB)
    assert sizes == (20.0, 7.0, 4.5, 2.5)
    # a chain that is all a resumed pass has left brings its pass process with it
    assert pf.CHAIN_LEFT_COMMIT_GB == 9.0
    # a new reserve for the start of a run leaves the ball step's pools as they were
    monkeypatch.setattr(pf, 'START_KEEP_GB', 3.0)
    assert '3.0 kept free' in pf.early_pass_room(True, lambda: 40.0)[1]
    assert pf.pool_procs(8, 1.0, free_commit=lambda: 9.5)[0] == 8


@pytest.mark.parametrize(
    'entries, kind',
    [
        (['?:\\pagefile.sys'], 'grows'),  # Windows manages every drive (this PC)
        (['c:\\pagefile.sys 0 0'], 'grows'),  # Windows manages the size on C:
        (['c:\\pagefile.sys 4096 16384'], 'grows'),  # a range: it grows up to the larger
        (['c:\\pagefile.sys 8192 8192'], 'fixed'),
        (['c:\\pagefile.sys 8192 8192', 'd:\\pagefile.sys 0 0'], 'grows'),
        ([], 'none'),
        ([''], 'none'),
        (['c:\\pagefile.sys big small'], None),
    ],
)
def test_the_page_file_setting_is_read_as_one_of_three(entries, kind):
    assert pf.page_file(lambda: entries) == kind


def test_a_page_file_setting_that_cannot_be_read_is_none():
    def boom():
        raise OSError('no registry')

    assert pf.page_file(boom) is None


@pytest.mark.parametrize('free', [30, 23, 20, 4])
@pytest.mark.parametrize('page', ['grows', None, 'fixed', 'none'])
def test_only_a_page_file_that_cannot_grow_refuses(monkeypatch, free, page):
    monkeypatch.setattr(pf, 'free_commit_gb', lambda: float(free))
    monkeypatch.setattr(pf, 'page_file', lambda: page)
    found, warned = pf.commit_problems(), pf.commit_warnings()
    short = free < 22.5
    assert bool(found) == (short and page in ('fixed', 'none'))
    assert bool(warned) == (short and page in ('grows', None))
    for line in found + warned:
        assert f'nly {free:.1f} GB of commit' in line and 'about 22.5 GB' in line
        assert 'restart' in line and '\n' not in line
    for line in warned:
        # plain words first, the figures in brackets at the end
        plain, figures = line.split(' (', 1)
        assert plain.startswith('This PC is short of memory') and 'goes on' in plain
        assert 'commit' not in plain and 'page file' not in plain
        assert figures.startswith(f'Only {free:.1f} GB of commit') and line.endswith('.)')
    if found:
        assert 'cannot grow' in found[0]


@pytest.mark.parametrize(
    'marks, need',
    [
        ([], 20.0),  # never started: the whole pass
        (['log.txt'], None),  # cut off somewhere: what is left cannot be told
        (['log.txt', 'zz1_q000.build.done'], None),
        (['log.txt', 'early.done'], 'chain'),  # only the shipped chain and the stitch are left
    ],
)
def test_what_a_pass_still_needs_is_read_from_its_marks(tmp_path, marks, need):
    half = tmp_path / 'zz1'
    if marks:
        half.mkdir()
        for m in marks:
            (half / m).touch()
    assert pf.pass_need_gb(half) == (pf.CHAIN_LEFT_COMMIT_GB if need == 'chain' else need)


@pytest.mark.parametrize(
    'left, free, refused, warned',
    [
        ([pf.CHAIN_LEFT_COMMIT_GB], 12.0, False, False),  # a chain left and room for it
        ([pf.CHAIN_LEFT_COMMIT_GB], 11.0, True, False),
        ([None], 12.0, False, True),  # cannot be told: warn, never refuse
        ([None], 30.0, False, False),
        ([None, 20.0], 12.0, True, False),  # the other half's pass has not begun
        ([None, pf.CHAIN_LEFT_COMMIT_GB], 12.0, False, True),
        ([20.0, 20.0], 23.0, False, False),
    ],
)
def test_a_resumed_pass_is_asked_only_what_it_still_needs(monkeypatch, left, free, refused, warned):
    monkeypatch.setattr(pf, 'free_commit_gb', lambda: free)
    monkeypatch.setattr(pf, 'page_file', lambda: 'fixed')
    assert bool(pf.commit_problems(left=left)) == refused
    assert bool(pf.commit_warnings(left=left)) == warned


@pytest.mark.parametrize('free, last', [(40, 'all checks pass'), (12, 'no check stops a run')])
def test_the_command_does_not_say_all_pass_after_a_warning(monkeypatch, capsys, free, last):
    monkeypatch.setattr(pf, 'problems', lambda need: [])
    monkeypatch.setattr(pf, 'free_commit_gb', lambda: float(free))
    monkeypatch.setattr(pf, 'page_file', lambda: 'grows')
    assert pf.main([]) == 0
    said = capsys.readouterr().out
    assert said.splitlines()[-1].startswith(last)
    assert ('all checks pass' in said) == ('WARNING' not in said)
