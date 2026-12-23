"""The saved answer moving with a flipped report, through the real Firestore client's transaction.

Only against the emulator (it needs `FIRESTORE_EMULATOR_HOST`; a normal test run skips this):

    npx firebase emulators:exec --only firestore --project pitchiq-test \
        ".venv/Scripts/python.exe -m pytest tests/test_team_flip_emulator.py"

The publisher writes with the Admin SDK, which no rule applies to, so this checks the code and
the transaction, not the rules (`firestore.rules` is unchanged and is covered by rules.test.js).
"""

import os

import pytest

pytest.importorskip('google.cloud.firestore')
if not os.environ.get('FIRESTORE_EMULATOR_HOST'):
    pytest.skip('needs the Firestore emulator (FIRESTORE_EMULATOR_HOST)', allow_module_level=True)

from google.auth.credentials import AnonymousCredentials  # noqa: E402
from google.cloud import firestore  # noqa: E402
from test_connect_fix import a_report  # noqa: E402

from pitchiq import publish_to_firestore as pub  # noqa: E402

LIGHT, DARK = [200.0, 128.0, 128.0], [60.0, 150.0, 150.0]


def report(team_a, team_b):
    out = []
    for i in range(4):
        out.append({'cluster_id': i, 'team': 'team_a', 'colour': list(team_a)})
        out.append({'cluster_id': 10 + i, 'team': 'team_b', 'colour': list(team_b)})
    return {**a_report(), 'clusters': out}


@pytest.fixture
def db():
    client = firestore.Client(project='pitchiq-test', credentials=AnonymousCredentials())
    yield client


def test_a_flipped_publish_moves_the_answer_once_with_the_report(db):
    match = db.collection('teams').document('T').collection('matches').document('flip-m1')
    match.set({'opponentName': 'x'})
    ours = match.collection('cvMapping').document('ours')
    players = match.collection('cvMapping').document('players')
    ours.set({'byCluster': {'team': 'team_a'}, 'updatedBy': 'coach-1'})

    pub.publish(report(LIGHT, DARK), 'T', 'flip-m1', client=db)  # the first report: nothing to move
    assert ours.get().to_dict()['byCluster']['team'] == 'team_a'
    players.set({'byCluster': {'3': 'p1'}})  # linked after it, as a coach does

    written = pub.publish(report(DARK, LIGHT), 'T', 'flip-m1', client=db)
    got = ours.get().to_dict()
    assert got['byCluster']['team'] == 'team_b' and got['updatedBy'] == 'coach-1'
    assert players.get().to_dict() == {'byCluster': {'3': 'p1'}}
    assert 'changed to team_b' in written['warnings'][0]
    identity = match.collection('cvStats').document('identity').get().to_dict()
    assert identity['clusters'][0]['colour'] == DARK
    assert match.collection('cvStats').document('summary').get().exists

    again = pub.publish(report(DARK, LIGHT), 'T', 'flip-m1', client=db)  # the same report again
    assert ours.get().to_dict()['byCluster']['team'] == 'team_b' and again['warnings'] == []


def test_kits_too_alike_leave_the_answer(db):
    close = [LIGHT[0] + 4, LIGHT[1], LIGHT[2]]
    match = db.collection('teams').document('T').collection('matches').document('flip-m2')
    match.set({'opponentName': 'x'})
    ours = match.collection('cvMapping').document('ours')
    ours.set({'byCluster': {'team': 'team_a'}})
    pub.publish(report(LIGHT, close), 'T', 'flip-m2', client=db)
    written = pub.publish(report(close, LIGHT), 'T', 'flip-m2', client=db)
    assert ours.get().to_dict()['byCluster']['team'] == 'team_a'
    assert 'too alike' in written['warnings'][0]
