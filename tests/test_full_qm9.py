import pytest
import torch
from torch_geometric.data import Data, Batch

from geomol.data import complete_edges
from geomol.full_qm9 import MultiPropertySubset, partition_ids, PROPERTY_INDICES
from geomol.multiproperty import MultiPropertyNet, evaluate


def sample(identifier=1,n=3):
    return Data(idx=identifier,z=torch.tensor([6,8,1][:n]),
                pos=torch.randn(n,3,dtype=torch.float64),
                edge_index=complete_edges(n),
                edge_attr=torch.zeros(n*(n-1),4,dtype=torch.float64),
                y=(torch.arange(19,dtype=torch.float64)+identifier).reshape(1,-1))


def test_partition_prior_exposure():
    ids = list(range(100))
    historical = [1,4,9,20,40]
    split = partition_ids(ids,historical,70,15,42)
    assert [len(split[k]) for k in ("train","val","test")] == [70,15,15]
    assert set(historical).issubset(split["train"])
    assert len(set(sum(split.values(),[]))) == 100
    assert split == partition_ids(ids[::-1],historical[::-1],70,15,42)


@pytest.mark.parametrize("ids,seen,train,val",[
    ([1,1,2],[1],1,1),([1,2,3],[9],1,1),([1,2,3],[1,2],1,1),
    ([1,2,3],[1],2,1),([1,2,3],[1,1],1,1)])
def test_bad_partition(ids,seen,train,val):
    with pytest.raises(ValueError):
        partition_ids(ids,seen,train,val,1)


def test_target_columns_and_batch():
    src = [sample(1),sample(2,1)]
    subset = MultiPropertySubset(src,[0,1])
    batch = Batch.from_data_list([subset[0],subset[1]])
    assert batch.y.shape == (2,7)
    torch.testing.assert_close(batch.y[0],src[0].y[0,list(PROPERTY_INDICES)])
    subset[0].y.fill_(999)
    assert src[0].y.max() < 999
    assert torch.equal(batch.batch[batch.complete_edge_index[0]],
                       batch.batch[batch.complete_edge_index[1]])


@pytest.mark.parametrize("reflection",[False,True])
def test_multitarget_invariance_and_gradients(reflection):
    torch.manual_seed(8)
    subset = MultiPropertySubset([sample(1),sample(4,2)],[0,1])
    batch = Batch.from_data_list([subset[0],subset[1]])
    model = MultiPropertyNet(width=16,channels=4).double()
    model.calibrate([batch],torch.device("cpu"))
    moved = batch.clone()
    q,_ = torch.linalg.qr(torch.randn(3,3,dtype=torch.float64))
    if bool(torch.linalg.det(q)<0) != reflection:
        q[:,0] *= -1
    moved.pos = batch.pos @ q.T + 1
    torch.testing.assert_close(model(batch),model(moved),atol=1e-9,rtol=1e-9)
    loss = model.normalized_loss(batch)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)
    assert len(evaluate(model,[batch],torch.device("cpu"))) == 7


def test_training_only_calibration():
    s = MultiPropertySubset([sample(1),sample(5),sample(99)],[0,1,2])
    train = Batch.from_data_list([s[0],s[1]])
    held = Batch.from_data_list([s[2]])
    model = MultiPropertyNet(width=16,channels=4).double()
    with pytest.raises(RuntimeError,match="Calibrate"):
        model(held)
    model.calibrate([train],torch.device("cpu"))
    expected = train.y.mean(0)
    torch.testing.assert_close(model.offset,expected)
    before = model(held).clone()
    held.y.fill_(1e9)
    torch.testing.assert_close(before,model(held))
    torch.testing.assert_close(model.offset,expected)


def test_duplicate_targets_rejected():
    with pytest.raises(ValueError):
        MultiPropertySubset([sample()],[0],indices=(1,1))
