'''Tests of LateralSpread: the shares of a step's Cherenkov light given to each
ring, interpolated linearly in the stage and ln(n - 1), as in Offline's
NKGDistributionTable::Fractions (testSampleNKGDist.cc).
'''
import numpy as np
import pytest

from CHASM.axis import LateralSpread as LS

DELTAS = np.exp(LS.log_delta)


def test_table_grid():
    '''The table's rings are the centres of ShowerSimulation's lX intervals.'''
    assert LS.n_t_delta_lX.shape == (LS.t.size, LS.log_delta.size, LS.lX.size)
    assert np.allclose(LS.lX, np.arange(-5.75, 1., .5))


def test_nodes_return_rows():
    '''At the tabulated stages and deltas the rows themselves come back.'''
    tt, dd = np.meshgrid(np.arange(LS.t.size), np.arange(DELTAS.size), indexing='ij')
    shares = LS.fractions(LS.t[tt.ravel()], DELTAS[dd.ravel()])
    assert np.allclose(shares, LS.n_t_delta_lX[tt.ravel(), dd.ravel()], rtol=1e-12, atol=0.)


def test_bilinear_in_cell():
    '''The middle of a cell is the mean of its corners, and a quarter of the way
    along the stage at a delta node is linear in the stage.'''
    i, j = 40, 20
    T = LS.n_t_delta_lX
    middle = LS.fractions(np.array([.5 * (LS.t[i] + LS.t[i + 1])]),
                          np.array([np.sqrt(DELTAS[j] * DELTAS[j + 1])]))[0]
    corners = .25 * (T[i, j] + T[i, j + 1] + T[i + 1, j] + T[i + 1, j + 1])
    assert np.allclose(middle, corners, rtol=1e-12, atol=0.)
    quarter = LS.fractions(np.array([LS.t[i] + .25 * (LS.t[i + 1] - LS.t[i])]),
                           np.array([DELTAS[j]]))[0]
    assert np.allclose(quarter, .75 * T[i, j] + .25 * T[i + 1, j], rtol=1e-12, atol=0.)


def test_beyond_stages_clamped():
    '''Stages beyond the table use its first or last stage (NaN the first).'''
    j = 5
    for stage in (LS.t[0] - 1., -1e30, -np.inf, np.nan):
        assert np.array_equal(LS.fractions(np.array([stage]), np.array([DELTAS[j]]))[0],
                              LS.n_t_delta_lX[0, j])
    for stage in (LS.t[-1] + 1., 1e30, np.inf):
        assert np.array_equal(LS.fractions(np.array([stage]), np.array([DELTAS[j]]))[0],
                              LS.n_t_delta_lX[-1, j])


@pytest.mark.parametrize('delta', [DELTAS[0] / 10, 1e-300, 0., -1., -np.inf, np.nan])
def test_below_deltas_clamped(delta):
    '''delta below the table, and delta <= 0 or NaN, use its first delta.'''
    assert np.array_equal(LS.fractions(np.array([LS.t[3]]), np.array([delta]))[0],
                          LS.n_t_delta_lX[3, 0])


@pytest.mark.parametrize('delta', [DELTAS[-1] * 10, 1., np.inf])
def test_above_deltas_clamped(delta):
    '''delta above the table uses its last delta.'''
    assert np.array_equal(LS.fractions(np.array([LS.t[3]]), np.array([delta]))[0],
                          LS.n_t_delta_lX[3, -1])


def test_shares_sum_to_one():
    '''Every set of shares is non-negative and adds up to 1.'''
    rng = np.random.default_rng(0)
    ts = rng.uniform(-30., 30., 5000)
    ds = np.exp(rng.uniform(np.log(1e-9), np.log(1e-2), ts.size))
    shares = LS.fractions(ts, ds)
    assert (shares >= 0.).all()
    assert np.allclose(shares.sum(axis=1), 1., rtol=0., atol=1e-12)


def test_nch_fractions_picks_ring():
    '''nch_fractions is the column of the ring nearest lX.'''
    rng = np.random.default_rng(1)
    ts = rng.uniform(-20., 20., 100)
    ds = np.exp(rng.uniform(np.log(1e-7), np.log(3e-4), ts.size))
    shares = LS.fractions(ts, ds)
    for k, lX in enumerate(LS.lX):
        assert np.array_equal(LS.nch_fractions(ts, ds, lX), shares[:, k])
        assert np.array_equal(LS.nch_fractions(ts, ds, lX + .2), shares[:, k])
