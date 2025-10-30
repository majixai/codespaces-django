import asyncio
from stocks.utils import advanced


def test_bitwise_ops():
    v = 0b0010
    v2 = advanced.bitwise_set(v, 0b0100)
    assert v2 == 0b0110
    assert advanced.bitwise_flags_set(v2, 0b0100)
    v3 = advanced.bitwise_clear(v2, 0b0010)
    assert v3 == 0b0100


def test_window_iterator_and_generator():
    seq = [1,2,3,4]
    it = advanced.WindowIterator(seq, 2)
    assert list(it) == [[1,2],[2,3],[3,4]]
    gen = advanced.data_stream_generator(seq, chunk=3)
    assert list(gen) == [[1,2,3],[4]]


def test_cache_and_timed():
    @advanced.simple_cache(ttl=1.0)
    def add(a,b):
        return a+b

    assert add(1,2) == 3
    assert hasattr(add, 'clear')


def test_trainer_wrapper_async_and_static():
    class Dummy:
        def predict(self, X):
            return 42

    tw = advanced.TrainerWrapper(Dummy())
    assert tw.static_info()['engine']
    res = tw.predict_cached([1,2,3])
    assert res == 42
    # test async
    loop = asyncio.new_event_loop()
    val = loop.run_until_complete(tw.predict_async([1]))
    assert val == 42
    loop.close()
