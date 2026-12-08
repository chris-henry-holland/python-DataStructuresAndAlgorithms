#!/usr/bin/env python

from typing import (
    Generator,
    Dict,
    List,
    Set,
    Tuple,
    Optional,
    Union,
)

import bisect
import functools
import itertools
import math
import random
import time

from algorithms.number_theory_algorithms import isqrt

Real = Union[int, float]

def largestLEpowN(
    num: Union[int, float],
    base: int=10,
) -> int:
    if num <= base: return 1
    base_lst = [base]
    while base_lst[-1] < num:
        base_lst.append(base_lst[-1] ** 2)
    if num == base_lst[-1]: return 1 << (len(base_lst) - 1)
    base_lst.pop()
    i = len(base_lst) - 1
    num //= pow(base, 1 << i)
    res = 1 << i
    while num >= base:
        i = bisect.bisect_right(base_lst, num) - 1
        num //= pow(base, 1 << i)
        res |= 1 << i
    return res
    
class SimplePrimeSieve(object):
    """
    Simple prime sieve (sieve of Eratosthenes)
    """
    def __init__(
        self,
        n_max: Optional[int]=None,
        use_p_lst: bool=True,
        sieve_max: Optional[int]=10 ** 7,
        prime_search_cycle_size_max: int=10 ** 5,
    ):
        if n_max is None: n_max = 3
        if sieve_max is not None:
            n_max = min(n_max, sieve_max)
        self.n_max = n_max
        self._sieve_max = sieve_max
        self.use_p_lst = use_p_lst
        self._prime_search_cycle_size_max = prime_search_cycle_size_max
        self.initialiseSieve()
        self.extendSieve(self.n_max)
    
    @property
    def sieve_max(self) -> int | None:
        return self._sieve_max

    @property
    def prime_search_cycle_size_max(self) -> int:
        return self._prime_search_cycle_size_max

    @staticmethod
    def _extendPrimeSearchCycleOneStepIfAllowed(
        psc_curr: tuple[int, int, int, bool],
        cycle_size_ub: Optional[int]=None,
        cycle_len_ub: Optional[int]=None,
    ) -> tuple[int, int, int, bool]:
        if psc_curr[-1]: return psc_curr
        p = psc_curr[0][1] if len(psc_curr[0]) > 1 else psc_curr[2] + 1
        cycle_len0 = psc_curr[2]
        cycle_len = cycle_len0 * p
        if cycle_len_ub is not None and cycle_len > cycle_len_ub:
            return (*psc_curr[:-1], True)
        if cycle_size_ub is None:
            cycle_size_ub = float("inf")
        cycle_sz0 = len(psc_curr[0])
        lst = []
        j = 0
        mult_nxt = p * psc_curr[0][j]
        #cycle_diff, mult_nxt = divmod(p * p, cycle_len0)
        #print(f"mult_nxt = {mult_nxt}")
        #too_big = False
        for num0 in range(0, cycle_len, cycle_len0):
            for i in range(cycle_sz0):
                if psc_curr[0][i] != mult_nxt:
                    lst.append(psc_curr[0][i] + num0)
                    if len(lst) > cycle_size_ub:
                        return (*psc_curr[:-1], True)
                    continue
                j += 1
                mult_nxt = (mult_nxt + p * (psc_curr[0][j] - psc_curr[0][j - 1])) if j < len(psc_curr[0]) else float("inf")
                #print(f"mult_nxt = {mult_nxt}")
            mult_nxt -= cycle_len0
        res = (lst, [*psc_curr[1], p], cycle_len, False)
        return res
        

    @staticmethod
    def _createPrimeSearchCycle(
        cycle_size_ub: int,
        cycle_len_ub: Optional[int]=None,
    ) -> tuple[list[int], list[int], int, bool]:
        if cycle_len_ub is None:
            cycle_len_ub = float("inf")
        if cycle_len_ub < 1 or cycle_size_ub < 1:
            return ([], [], 0, True)
        if cycle_len_ub == 1:
            return ([0], [], 1, True)
        if cycle_size_ub < 2 or cycle_len_ub < 6:
            return ([1], [2], 2, True)
        res = ([1, 5], [2, 3], 6, False)

        while not res[-1]:
            res = SimplePrimeSieve._extendPrimeSearchCycleOneStepIfAllowed(
                res,
                cycle_size_ub=cycle_size_ub,
                cycle_len_ub=cycle_len_ub,
            )
        return res
        """
        #print(res)
        while True:
            p = res[0][1]
            cycle_len = res[2] * p
            if cycle_len > cycle_len_ub: break
            lst = []
            i = 0
            j = 0
            mult_nxt = p * res[0][j]
            #print(f"mult_nxt = {mult_nxt}")
            #too_big = False
            for num0 in range(0, cycle_len, res[2]):
                for i in range(len(res[0])):
                    if res[0][i] != mult_nxt:
                        lst.append(res[0][i] + num0)
                        if len(lst) > cycle_size_ub:
                            #print("too big")
                            break
                        continue
                    #j0 = j
                    #j = (j + 1) % len(res[0])
                    #mult_nxt += p * (res[0][j] - res[0][j0])
                    j += 1
                    mult_nxt = (mult_nxt + p * (res[0][j] - res[0][j - 1])) if j < len(res[0]) else float("inf")
                    #print(f"mult_nxt = {mult_nxt}")
                else:
                    mult_nxt -= res[2]
                    continue
                break
                #if too_big: break
            else:
                res = [lst, res[1], cycle_len]
                res[1].append(p)
                #print(res)
                continue
            break
        return res
        """
        """
        p_prod = 1
        p_lst = []
        for p in self.primeGenerator(p_max=None, sieve_extend_max=None):
            p_prod2 = p_prod * p
            if p_prod2 > cycle_len_ub: break
            p_lst.append(p)
            p_prod = p_prod2
        sieve = [True] * p_prod
        sieve[0] = False
        for p in p_lst:
            sieve[p] = False
            for num in range(p * p, p_prod, p):
                sieve[num] = False
        return ([x for x in range(p_prod) if sieve[x]], p_lst, p_prod)
        """
    
    def _updatePrimeSearchCycle(
        self,
        target: Optional[int],
        cycle_size_ub: int,
        cycle_len_ub: Optional[int]=None,
    ) -> None:
        #cycle_len_ub = target if cycle_len_ub is None else min(cycle_len_ub, target)
        psc_curr = getattr(self, "_prime_search_cycle", ([1], [2], 2, False))
        #print(f"initial psc = {psc_curr}")
        changed = not hasattr(self, "_prime_search_cycle")
        while not psc_curr[-1] and (target is None or psc_curr[2] < target):
            psc_curr = self._extendPrimeSearchCycleOneStepIfAllowed(
                psc_curr,
                cycle_size_ub,
                cycle_len_ub,
            )
            if not psc_curr[-1]: changed = True
        if changed:
            setattr(self, "_prime_search_cycle", psc_curr)
            #print(f"updated psc = {psc_curr}")
        return

    def getPrimeSearchCycle(
        self,
        target: Optional[int]=None,
    ) -> tuple[list[int], list[int], int, bool]:
        self._updatePrimeSearchCycle(
            target,
            cycle_size_ub=self.prime_search_cycle_size_max,
            cycle_len_ub=None,
        )
        return getattr(self, "_prime_search_cycle", None)

    """
    @property
    def prime_search_cycle(self) -> tuple[list[int], list[int], int]:
        res = getattr(self, "_prime_search_cycle", None)
        if res is None:
            #cycle_len_ub = self.sieve_max * self.sieve_max
            res = self._createPrimeSearchCycle(self.prime_search_cycle_size_max)
            setattr(self, "_prime_search_cycle", res)
        return res
    """
    def _primeGeneratorUsingPrimeSearchCycle(
        self,
        p_min: int=0,
        p_max: Optional[int]=None,
    ) -> Generator[int, None, None]:
        #print(f"calling _primeGeneratorUsingPrimeSearchCycle() with p_min = {p_min}, p_max = {p_max}")
        p_max2 = float("inf") if p_max is None else p_max
        if p_max2 < p_min: return
        psc, p_lst, cycle_len, _ = self.getPrimeSearchCycle(target=None if p_max is None else isqrt(p_max))
        
        #print(psc, p_lst, cycle_len)
        p_lst_len_curr = len(p_lst)
        i = bisect.bisect_left(p_lst, p_min)
        for i in itertools.count(i):
            if i >= len(p_lst): break
            elif p_lst[i] > p_max2: return
            #print(f"yielding prime {p_lst[i]}")
            yield p_lst[i]
            #print(f"resuming generator after yield of prime {p_lst[i]}")
            # Guard against changes to prime search cycle between yields
            if len(p_lst) != p_lst_len_curr:
                yield from self._primeGeneratorUsingPrimeSearchCycle(p_lst[i] + 1, p_max)
                return
        #print(f"psc = {psc}, p_lst = {p_lst}, cycle_len = {cycle_len}")
        #for i in range(i, len(p_lst)):
        #    if p_lst[i] > p_max: return
        #    yield p_lst[i]
        #if p_min < cycle_len:
        #    raise ValueError(
        #        "p_min must be no less than the prime search "
        #        f"cycle length (in this case {cycle_len})"
        #    )

        def primeTest(p: int) -> bool:
            return self.isPrime(
                p,
                extend_sieve=False,
                extend_sieve_sqrt=False,
                use_miller_rabin_screening=True,
                n_miller_rabin_trials=10,
            )

        r = p_min % cycle_len
        num0 = p_min - r
        i0 = bisect.bisect_left(psc, r)
        #print(f"num0 = {num0}, i0 = {i0}, psc = {psc}")
        num0_it = itertools.count(num0, step=cycle_len) if p_max is None else range(num0, p_max - cycle_len + 1, cycle_len)
        for num0 in num0_it:
            for i in range(i0, len(psc)):
                p = num0 + psc[i]
                #print(f"prime candidate = {p}")
                if not primeTest(p): continue
                #print(f"yielding prime {p}")
                yield p
                #print(f"resuming generator after yield of prime {p}")
                # Guard against changes to prime search cycle between yields
                if len(p_lst) != p_lst_len_curr:
                    yield from self._primeGeneratorUsingPrimeSearchCycle(p + 1, p_max)
                    return
            i0 = 0
        # Note- can only reach here if p_max is an integer
        r2 = (p_max % cycle_len)
        num0 = p_max - r2
        i2 = bisect.bisect_right(psc, r2)
        #print(f"p_max = {p_max}, num0 = {num0}, i2 = {i2}, psc = {psc}")
        for i in range(i0, i2):
            p = num0 + psc[i]
            if not primeTest(p): continue
            #print(f"yielding prime {p}")
            yield p
            #print(f"resuming generator after yield of prime {p}")
            # Guard against changes to prime search cycle between yields
            if len(p_lst) != p_lst_len_curr:
                yield from self._primeGeneratorUsingPrimeSearchCycle(p + 1, p_max)
                return
        return

    def _reversePrimeGeneratorUsingPrimeSearchCycle(
        self,
        p_max: int,
        p_min: int=0,
    ) -> Generator[int, None, None]:
        # TODO
        #print(f"calling _primeGeneratorUsingPrimeSearchCycle() with p_min = {p_min}, p_max = {p_max}")
        #p_max2 = float("inf") if p_max is None else p_max
        p_min = max(p_min, 2)
        
        if p_max < p_min: return

        psc_mx = isqrt(p_max)
        psc, p_lst, cycle_len, _ = self.getPrimeSearchCycle(target=None if p_max is None else psc_mx)
        #print(f"psc = {psc}, p_lst = {p_lst}, cycle_len = {cycle_len}")
        r_max = p_max % cycle_len
        num0_max = p_max - r_max

        p_lst_len_curr = len(p_lst)

        def primeTest(p: int) -> bool:
            return self.isPrime(
                p,
                extend_sieve=False,
                extend_sieve_sqrt=False,
                use_miller_rabin_screening=True,
                n_miller_rabin_trials=10,
            )

        i_mx = bisect.bisect_right(psc, r_max)
        #print(f"r_max = {r_max}, i_mx = {i_mx}")
        #print(f"num0 = {num0}, i0 = {i0}, psc = {psc}")
        num0_it = range(num0_max, p_min, -cycle_len)
        for num0 in num0_it:
            for i in reversed(range(i_mx)):
                p = num0 + psc[i]
                #print(f"prime candidate = {p}")
                if not primeTest(p): continue
                #print(f"yielding prime {p}")
                yield p
                #print(f"resuming generator after yield of prime {p}")
                # Guard against changes to prime search cycle between yields
                if len(p_lst) != p_lst_len_curr:
                    yield from self._reversePrimeGeneratorUsingPrimeSearchCycle(p_max=p - 1, p_min=p_min)
                    return
            i_mx = len(psc)
        r0 = (p_min % cycle_len)
        num0 = p_min - r0
        i_mn = bisect.bisect_left(psc, r0)
        #print(f"num0 = {num0}, i_mn = {i_mn}, i_mx = {i_mx}")
        #print(f"p_max = {p_max}, num0 = {num0}, i2 = {i2}, psc = {psc}")
        for i in reversed(range(i_mn, i_mx)):
            p = num0 + psc[i]
            if not primeTest(p): continue
            #print(f"yielding prime {p}")
            yield p
            #print(f"resuming generator after yield of prime {p}")
            # Guard against changes to prime search cycle between yields
            if len(p_lst) != p_lst_len_curr:
                yield from self._primeGeneratorUsingPrimeSearchCycle(p_max=p - 1, p_min=p_min)
                return

        
        j_mn = bisect.bisect_left(p_lst, p_min)
        j_mx = bisect.bisect_right(p_lst, p_max, lo=j_mn)
        for j in reversed(range(j_mn, j_mx)):
            yield p_lst[j]
        return

    def initialiseSieve(self) -> None:
        self.sieve = [False, False, True, True]
        if self.use_p_lst:
            self.p_lst = [2, 3]

    def _sievedPrimesGenerator(self, p_max: int) -> Generator[int, None, None]:
        # Assumes without checking that p_max is within the extent of the sieve
        if self.use_p_lst:
            i_max = bisect.bisect_right(self.p_lst, p_max)
            for i in range(0, i_max): yield self.p_lst[i]
            return
        yield from self._primeGeneratorUsingPrimeSearchCycle(p_min=0, p_max=len(self.sieve) - 1)
        return

    def _updateCompositeSieveEntry(self, num: int, spf: int, spf_complement: int) -> None:
        self.sieve[num] = False
        return

    def _initialSieveExtension(self, n_max_end: int) -> int:
        n_max_start = len(self.sieve) - 1
        self.sieve.extend([True for x in range(n_max_start + 1, n_max_end + 1)])

    def _propogateKnownPrimesIntoExtendedSieve(
        self,
        n_max_start: int,
    ) -> None:
        n_max_end = len(self.sieve) - 1
        p_max = isqrt(n_max_end)
        for p in self._sievedPrimesGenerator(p_max):
            for i in range(max(p, (n_max_start // p) + 1), (n_max_end // p) + 1):
                num = p * i
                self._updateCompositeSieveEntry(num, p, i)#self.sieve[i2] = False
        return

    def _incorporateIntegerIntoSieve(
        self,
        p: int,
        n_max_start: int,
    ) -> None:
        n_max_end = len(self.sieve) - 1
        if p > n_max_end or not self.sieve[p]: return
        if self.use_p_lst:
            self.p_lst.append(p)
        for i in range(max(p, (n_max_start // p) + 1), (n_max_end // p) + 1):
            num = p * i
            self._updateCompositeSieveEntry(num, p, i)#self.sieve[i2] = False
        return

    def extendSieve(self, n_max: int) -> None:
        #print(f"using extendSieve() with n_max = {n_max}")
        #if not self.use_p_lst:
        #    return self.extendSieveNoPLst(n_max)
        #since = time.time()
        if self.sieve_max is not None:
            n_max = min(n_max, self.sieve_max)
        #print(f"n_max = {n_max}")
        n_orig = len(self.sieve) - 1
        if n_orig >= n_max: return
        #sieve = self.sieve
        #p_lst = self.p_lst
        self._initialSieveExtension(n_max)
        p_max = min(isqrt(n_max), n_orig)
        #print(f"self.sieve = {self.sieve}")
        #print(f"self.p_lst = {self.p_lst}")
        #print(f"n_orig = {n_orig}")
        for p in self.primeGenerator(p_min=0, p_max=p_max, sieve_extend_max=0):
            #print(f"extend sieve p = {p}")
            #if p * p > n_max: break
            for i in range(max(p, (n_orig // p) + 1), (n_max // p) + 1):
                num = p * i
                self._updateCompositeSieveEntry(num, p, i)#sieve[i2] = False

        def incorporatePrime(p: int) -> None:
            #print(f"p = {p}")
            if not self.sieve[p]: return
            if self.use_p_lst: self.p_lst.append(p)
            for i in range(max(p, (n_orig // p) + 1), (n_max // p) + 1):
                num = p * i
                self._updateCompositeSieveEntry(num, p, i)#sieve[i2] = False
            return
        
        # Using the fact that primes greater than 2 are 1 modulo 2
        start = n_orig + 1# + (n_orig & 1)
        end = isqrt(n_max)
        #print(f"extendSieve() psc = {getattr(self, '_prime_search_cycle', None)}")
        #print(start, end)
        for p in self._primeGeneratorUsingPrimeSearchCycle(p_min=start, p_max=end):
            incorporatePrime(p)
        if not self.use_p_lst: return
        #print("adding new primes to self.p_lst")
        for p in self._primeGeneratorUsingPrimeSearchCycle(p_min=max(n_orig, end) + 1, p_max=n_max):
            if self.sieve[p]: self.p_lst.append(p)
            

        #p = start - 2
        #for p in range(start, end + 1, 2):
        #    incorporatePrime(p)
        #for p in range(p + 2, n_max + 1, 2):
        #    if sieve[p]: p_lst.append(p)
        return

    """
    def extendSieveNoPLst(self, n_max: int):
        # TODO- incorporate into extendSieve() using primeGenerator() (or similar)
        if self.sieve_max is not None:
            n_max = min(n_max, self.sieve_max)
        n_orig = len(self.sieve) - 1
        if n_orig >= n_max: return
        sieve = self.sieve
        self._initialSieveExtension(n_max)
        for i in range(max(2, (n_orig >> 1) + 1), (n_max >> 1) + 1):
            self._updateCompositeSieveEntry(i << 1, 2, i)
        for p in range(3, n_max + 1, 2):
            if p * p > n_max: break
            if not sieve[p]: continue
            for i in range(max(p, (n_orig // p) + 1), (n_max // p) + 1):
                num = p * i
                self._updateCompositeSieveEntry(num, p, i)#sieve[i2] = False
        return
    """

    @staticmethod
    def _millerRabinTrial(
        n: int,
        s: int,
        d: int,
        a: int,
    ) -> bool:
        x = pow(a, d, n)
        for _ in range(s):
            y = pow(x, 2, n)
            if y == 1 and x != 1 and x != n - 1:
                return False
            x = y
        if y != 1: return False
        return True
    
    def millerRabinPrimalityTest(
        self,
        n: int,
        a_vals: List[int],
        max_n_additional_trials: int=3
    ) -> bool:
        seen = {0}
        s = 1
        d = (n - 1) >> 1
        while not d & 1:
            d >>= 1
            s += 1
        for a in set(a_vals):
            seen.add(a)
            if not self._millerRabinTrial(n, s, d, a): return False
        for _ in range(min(max_n_additional_trials, n - len(seen) - 2)):
            a = 0
            while a in seen:
                a = random.randrange(2, n - 1)
            seen.add(a)
            if not self._millerRabinTrial(n, s, a): return False
        return True
    
    def millerRabinPrimalityTestWithKnownBounds(
        self,
        n: int,
        max_n_additional_trials_if_above_max: int=10,
    ) -> Tuple[bool, bool]:
        # List from https://en.wikipedia.org/wiki/Miller%E2%80%93Rabin_primality_test
        # index 0 signifies if the test shows n is a prime, index
        # 1 signifies whether that test definitely gave the correct
        # answer
        if n <= 1: return (False, True)
        elif n == 2: return (True, True)
        thresholds = [
            (2_047, [2]),
            (1_373_653, [3]),
            (25_326_001, [5]),
            (3_215_031_751, [7]),
            (2_152_302_898_747, [11]),
            (3_474_749_660_383, [13]),
            (341_550_071_728_321, [17]),
            (3_825_123_056_546_413_051, [19, 23]),
            (318_665_857_834_031_151_167_461, [29, 31, 37]),
            (3_317_044_064_679_887_385_961_981, [41])
        ]
        seen = {0}
        s = 1
        d = (n - 1) >> 1
        while not d & 1:
            d >>= 1
            s += 1
        for m, a_lst in thresholds:
            #if n < m: return (True, True)
            for a in a_lst:
                seen.add(a)
                if not self._millerRabinTrial(n, s, d, a): return (False, True)
            if n < m: return (True, True)
        #if n <= mx: return (True, True)
        for _ in range(min(max_n_additional_trials_if_above_max, n - len(seen) - 2)):
            a = 0
            while a in seen:
                a = random.randrange(2, n - 1)
            seen.add(a)
            if not self._millerRabinTrial(n, s, d, a): return (False, True)
        return (True, False)
    
    def _isPrimeFromSieve(self, n: int) -> bool:
        return self.sieve[n]

    def isPrime(
        self,
        n: int,
        extend_sieve: bool=False,
        extend_sieve_sqrt: bool=False,
        use_miller_rabin_screening: bool=True,
        n_miller_rabin_trials: int=3,
    ) -> bool:
        """
        Checks if the strictly positive integer n is prime.
        
        Args:
            Required positional:
            n (int): The strictly positive integer whose status as a
                    prime number is to be assessed
            
            Optional named:
            extend_sieve (bool): Whether the prime sieve should be extended
                    up to n (if it currently does not extend that far) to
                    check for the prime.
                    Note that in general, in checking a single prime this
                    option makes the search significantly slower and uses
                    more memory, but is more efficient if checking multiple
                    primes of similar size.
                Default: False
            extend_sieve_sqrt (bool): If extend_sieve is given as False and
                    the sieve currently does not extend that far, whether
                    to extend the sieve up to the square root of n.
                    This is a compormise between fully extending the sieve
                    and not extending the sieve at all.
                Default: False
            use_miller_rabin_screening (bool): Uses Miller-Rabin primality
                    test to see if this test shows that n is definitely
                    composite before performing the full primality check.
                Default: True
            n_miller_rabin_trials (int): If use_miller_rabin_screening
                    is set to True, how many different trials of the
                    Miller-Rabin primality test (with different bases each
                    time) each return that n may be prime before performing
                    the full primality test in the case that the number
                    is larger than the limits for which Miller-Rabin is
                    known to be accurate for given trial numbers.
                Default: 3
        
        Returns:
        Boolean (bool) giving whether or not n is a prime number.
        """
        if len(self.sieve) > n:
            #self.extendSieve(n)
            return self._isPrimeFromSieve(n)
        if use_miller_rabin_screening:
            res0, certain = self.millerRabinPrimalityTestWithKnownBounds(
                n,
                max_n_additional_trials_if_above_max=n_miller_rabin_trials,
            )
            if certain: return res0
        if extend_sieve:
            self.extendSieve(n)
        if len(self.sieve) > n:
            return self._isPrimeFromSieve(n)
        n_sqrt = isqrt(n)
        for p in self.primeGenerator(n_sqrt, sieve_extend_max=n_sqrt if extend_sieve_sqrt else 0):
            #print(f"p = {p} of {n_sqrt} (n = {n})")
            if not n % p: return False
        """
        if self.use_p_lst:
            for p in self.p_lst:
                if p > sqrt: return True
                elif not n % p:
                    return False
        else:
            if not n & 1: return False
            for p in range(3, min(len(self.sieve), sqrt + 1), 2):
                if self.sieve[p] and not n % p:
                    return False
        """
        #p = len(self.sieve)
        #p += not p & 1
        #for p in range(p, sqrt + 1, 2):
        #    if not n % p:
        #        return False
        return True

    def nextLargerPrime(self, num: Real) -> int:
        """
        Calculates the smallest prime number that is strictly greater
        than num.

        Args:
            Required positional:
            num (int/float): The number giving the exclusive lower bound on
                    the prime number to be returned.

        Returns:
        Integer (int) giving the smallest prime number that is strictly
        greater than num.
        """
        if num < 2: return 2
        if self.use_p_lst and num < self.p_lst[-1]:
            i = bisect.bisect_right(self.p_lst, num)
            return self.p_lst[i]
        return next(
            self._primeGeneratorUsingPrimeSearchCycle(
                p_min=math.floor(num) + 1,
                p_max=None,
            )
        )

    def nextSmallerPrime(self, num: Real) -> int:
        """
        Calculates the largest prime number that is strictly less
        than num.

        Args:
            Required positional:
            num (int/float): The number giving the exclusive upper bound on
                    the prime number to be returned.

        Returns:
        Integer (int) giving the smallest prime number that is strictly
        less than num or -1 if no such prime exists.
        """
        if num <= 2: return -1
        p_min = len(self.sieve) * self.use_p_lst
        #print(self.sieve)
        #print(f"p_min = {p_min}")
        try:
            res = next(
                self._reversePrimeGeneratorUsingPrimeSearchCycle(
                    p_max=math.ceil(num) - 1,
                    p_min=p_min,
                )
            )
            #print("hi")
            return res
        except StopIteration:
            if not self.use_p_lst: return -1
        j = bisect.bisect_left(self.p_lst, num) - 1
        return self.p_lst[j] if j >= 0 else -1
        """
        num0 = p_min - r
        i0 = bisect.bisect_left(psc, r)
        #print(f"num0 = {num0}, i0 = {i0}, psc = {psc}")
        num0_it = itertools.count(num0, step=cycle_len) if p_max is None else range(num0, p_max - cycle_len + 1, cycle_len)
        for num0 in num0_it:
            for i in range(i0, len(psc)):
                p = num0 + psc[i]
                #print(f"prime candidate = {p}")
                if primeTest(p):
                    #print(f"yielding prime {p}")
                    yield p
                    #print(f"resuming generator after yield of prime {p}")
                    # Guard against changes to prime search cycle between yields
                    if len(p_lst) != p_lst_len_curr:
                        yield from self._primeGeneratorUsingPrimeSearchCycle(p + 1, p_max)
                        return
            i0 = 0
        # Note- can only reach here if p_max is an integer
        r2 = (p_max % cycle_len)
        num0 = p_max - r2
        i2 = bisect.bisect_right(psc, r2)
        #print(f"p_max = {p_max}, num0 = {num0}, i2 = {i2}, psc = {psc}")
        for i in range(i0, i2):
            p = num0 + psc[i]
            if primeTest(p):
                #print(f"yielding prime {p}")
                yield p
                #print(f"resuming generator after yield of prime {p}")
                # Guard against changes to prime search cycle between yields
                if len(p_lst) != p_lst_len_curr:
                    yield from self._primeGeneratorUsingPrimeSearchCycle(p + 1, p_max)
                    return
        return
        """

    def getSmallestPrimeFactor(self, n: int) -> int:
        """
        Gives the smallest prime factor of a strictly positive integer.
        Accomplishes this using the sieve (so will extend the sieve
        to that number if not already covering that number).

        Args:
            Required positional:
            n (int): The strictly positive integer whose smallest
                    prime factor is to be found.
        
        Returns:
        Integer (int) giving the smallest prime factor of n if n
        is greater than 1, otherwise -1 (signifying that the
        number has no prime factors).
        """
        if n <= 1: return -1
        if self.isPrime(
            n,
            extend_sieve=False,
            extend_sieve_sqrt=False,
            use_miller_rabin_screening=True,
            n_miller_rabin_trials=10,
        ):
            return n
        n_sqrt = isqrt(n)
        for p in self.primeGenerator(p_min=None, p_max=n_sqrt):
            if not n % p: break
        return p

    def primeGenerator(
        self,
        p_min: Optional[int]=None,
        p_max: Optional[int]=None,
        sieve_extend_max: Optional[int]=None,
    ) -> Generator[int, None, None]:
        """
        Generates the primes in order of increasing size, from the smallest
        prime no less than p_min (or, if p_min is not given, the smallest
        prime 2). If p_max is provided as an integer, the primes up to the
        largest prime not exceeding p_max. If p_max is not provided or is
        given as None, there is no upper bound on the primes yielded. In
        this case, given that there are infinitely many prime numbers,
        this generator does  not terminate by itself, so any loop utilising
        this generator must contain a break or return statement.
        
        Args:
            Optional named:
            p_min (int or None): If given as an integer, specifies the
                    inclusive lower bound on the size of prime numbers
                    yielded. If not given, or given as None, primes are
                    yielded starting with the smallest prime (2).
                Default: None
            p_max (int or None): If given as an integer, specifies the
                    inclusive upper bound on the size of prime numbers
                    yielded. If not given, or given as None, there is
                    no upper bound on the prime numbers yielded, and
                    consequently the generator will not of itself
                    terminate.
                Default: None
            sieve_extend_max (int or None): If given as an integer no
                    greater than the attribute sieve_max, specifies
                    the maximum number the prime sieve is permitted
                    to be extended when generating primes. If not given,
                    given as None, or given as an integer exceeding the
                    attribute sieve_max, then the sieve will be permitted
                    to extend up to the attribute sieve_max.

        Yields:
        Integer (int), with (for integer i) the ith item yielded
        being the ith prime
        """
        #print(f"Using primeGenerator() with p_min = {p_min}, p_max = {p_max}, sieve_extend_max = {sieve_extend_max}")
        if p_min is None: p_min = 0
        p_min = max(p_min, 2)
        p_max2 = float("inf") if p_max is None else p_max
        if p_max2 < p_min: return
        sieve_extend_max = self.sieve_max if sieve_extend_max is None else min(sieve_extend_max, self.sieve_max)
        sieve_extend_max = min(sieve_extend_max, p_max2)

        n_mx = min(sieve_extend_max, (10 ** (largestLEpowN(len(self.sieve) - 1, base=10) + 1)))
        #print(self.p_lst)
        #print(self.sieve)
        #print(getattr(self, "_prime_search_cycle", None))
        if self.use_p_lst:
            #print("hi")
            i = bisect.bisect_left(self.p_lst, p_min)
            #print(f"i0 = {i}")
            if p_max is None:
                for i in range(i, len(self.p_lst)):
                    yield self.p_lst[i]
            else:
                i_max = bisect.bisect_right(self.p_lst, p_max)
                for i in range(i, i_max):
                    yield self.p_lst[i]
                else: i = i_max
                if p_max < len(self.sieve): return
                #sieve_extend_max = min(sieve_extend_max, p_max)
            while True:
                #print("calling extendSieve()")
                self.extendSieve(n_mx)
                #print("finished extendSieve()")
                if i < len(self.p_lst) and self.p_lst[i] < p_min:
                    i = bisect.bisect_left(self.p_lst, p_min, lo=i)
                #print(f"p_lst = {self.p_lst}")
                for i in range(i, len(self.p_lst)):
                    yield self.p_lst[i]
                else: i = len(self.p_lst)
                if n_mx >= sieve_extend_max: break
                n_mx = min(n_mx * 10, sieve_extend_max)
            #print(f"p_min = {max(p_min, n_mx + 1)}")
            yield from self._primeGeneratorUsingPrimeSearchCycle(p_min=max(p_min, n_mx + 1), p_max=p_max)
            return
        # Review- find a way to achieve this using a single iterator (so do not need to
        # re-calculate the starting point in the prime search cycle every time the sieve
        # is extended)
        for p in self._primeGeneratorUsingPrimeSearchCycle(p_min=p_min, p_max=len(self.sieve) - 1):
            if self._isPrimeFromSieve(p): yield p
        while True:
            self.extendSieve(n_mx)
            #print(f"p_lst = {self.p_lst}")
            for p in self._primeGeneratorUsingPrimeSearchCycle(p_min=p_min, p_max=len(self.sieve) - 1):
                yield p
            if n_mx >= sieve_extend_max: break
            n_mx = min(n_mx * 10, sieve_extend_max)
        #print(self._prime_search_cycle)
        #yield 2
        #for p in range(3, min(p_max2, len(self.sieve)), 2):
        #    if self._isPrimeFromSieve(p):
        #        yield p
        #print("hi1")
        #print(f"i = {i}")
        #n_mx = 10 ** (math.ceil(math.log(len(self.sieve) - 1, 10)) + 1)
        
        #print("hi2")
        #print(f"n_mx = {n_mx}")
        yield from self._primeGeneratorUsingPrimeSearchCycle(p_min=n_mx + 1, p_max=p_max)
        #print(self._prime_search_cycle)
        return
        
    
    def reversePrimeGenerator(
            self,
            p_max: int,
            p_min: Optional[int]=None,
            sieve_extend_max: Optional[int]=None,
        ) -> Generator[int, None, None]:
            """
            Generates the primes in order of decreasing size, starting with
            the largest prime that does not exceed p_max and ending with
            the smallest prime no less than p_min (or, if p_min is not given,
            the smallest prime 2).
            
            Args:
                Required positional:
                p_max (int or None): Specifies the inclusive upper bound
                        on the size of prime numbers yielded.

                Optional named:
                p_min (int or None): If given as an integer, specifies the
                        inclusive lower bound on the size of prime numbers
                        yielded. If not given, or given as None, primes are
                        yielded starting with the smallest prime (2).
                    Default: None
                sieve_extend_max (int or None): If given as an integer no
                        greater than the attribute sieve_max, specifies
                        the maximum number the prime sieve is permitted
                        to be extended when generating primes. If not given,
                        given as None, or given as an integer exceeding the
                        attribute sieve_max, then the sieve will be permitted
                        to extend up to the attribute sieve_max.
    
            Yields:
            Integer (int), with (for integer i) the ith item yielded
            being the ith prime
            """
            #print(f"Using primeGenerator() with p_min = {p_min}, p_max = {p_max}, sieve_extend_max = {sieve_extend_max}")
            if p_min is None: p_min = 0
            p_min = max(p_min, 2)
            p_max2 = float("inf") if p_max is None else p_max
            if p_max2 < p_min: return
            sieve_extend_max = self.sieve_max if sieve_extend_max is None else min(sieve_extend_max, self.sieve_max)
            sieve_extend_max = min(sieve_extend_max, p_max2)
            self.extendSieve(sieve_extend_max)
            p_min2 = max(p_min, len(self.sieve)) if self.use_p_lst else p_min
            yield from self._reversePrimeGeneratorUsingPrimeSearchCycle(p_max, p_min=p_min2)
            if not self.use_p_lst: return
            j_mn = bisect.bisect_left(self.p_lst, p_min)
            j_mx = bisect.bisect_left(self.p_lst, p_min2)
            for j in reversed(range(j_mn, j_mx)):
                yield self.p_lst[j]
            return

    def primeCountingFunction(self, n: Union[int, float]) -> int:
        """
        Gives the number of prime numbers less than or equal to a given
        number
        
        Args:
            Required positional:
            n (int/float): The number up to which the prime numbers are
                    to be counted
        
        Returns:
        Integer (int) giving the number of prime numbers no greater
        than n.
        """
        if n < 2: return 0
        if not self.use_p_lst:
            return NotImplementedError("This method requires the SimplePrimeSieve "
                    "object to have use_p_lst set to True.")
        n = int(n)
        self.extendSieve(n)
        return bisect.bisect_right(self.p_lst, n)

    def primeFactors(self, n: int) -> list[int]:
        """
        Gives the ordered list of distinct prime factors of a
        strictly positive integer.
        
        Args:
            Required positional:
            n (int): The strictly positive integer of which the distinct
                    prime factors are to be found.
        
        Returns:
        List of ints, the ordered list of prime factors of n in strictly
        increasing order.
        """
        if not isinstance(n, int):
            raise TypeError("n must be an integer")
        if n <= 0:
            raise ValueError("n must be a strictly positive integer")
        n_sqrt = isqrt(n)
        if self.isPrime(n): return [n]
        res = []
        n2 = n
        for p in self.primeGenerator(p_max=n_sqrt):
            if p * p > n2: break
            n3, r = divmod(n2, p)
            if r: continue
            n2 = n3
            res.append(p)
            n3, r = divmod(n2, p)
            while not r:
                n2 = n3
                n3, r = divmod(n2, p)
            if self.isPrime(n2): break
        if n2 > 1: res.append(n2)
        return res

    def primeFactorisation(self, n: int) -> dict[int, int]:
        """
        Gives the prime factorisation of a strictly positive integer.
        Note that by the Fundamental Theorem of Arithmetic this
        factorisation is guaranteed to be unique.
        
        Args:
            Required positional:
            n (int): The strictly positive integer of which the prime
                    factorisation is to be found.
        
        Returns:
        Dictionary (dict) whose keys are the complete set of prime
        factors of n (as ints) and whose values are the corresponding
        power of that prime in the factorisation (also as ints).
        """
        if not isinstance(n, int):
            raise TypeError("n must be an integer")
        if n <= 0:
            raise ValueError("n must be a strictly positive integer")
        n_sqrt = isqrt(n)
        if self.isPrime(n): return {n: 1}
        res = {}
        n2 = n
        for p in self.primeGenerator(p_max=n_sqrt):
            #print(f"yielded p = {p}")
            if p * p > n2: break
            n3, r = divmod(n2, p)
            if r: continue
            n2 = n3
            res[p] = 1
            n3, r = divmod(n2, p)
            while not r:
                res[p] += 1
                n2 = n3
                n3, r = divmod(n2, p)
            if self.isPrime(n2): break
        if n2 > 1: res[n2] = 1
        return res
    
    def factorCount(self, n: int) -> int:
        """
        Gives the number of positive factors of a strictly positive
        integer.
        
        Args:
            Required positional:
            n (int): The strictly positive integer for which the number
                    of positive factors is to be calculated
        
        Returns:
        Integer (int) giving the number of positive factors on n.
        """
        p_fact = self.primeFactorisation(n)
        res = 1
        for v in p_fact.values():
            res *= v + 1
        return res
    
    def factors(self, n: int) -> list[int]:
        """
        Gives the complete set of positive factors of a strictly positive
        integer.
        
        Args:
            Required positional:
            n (int): The strictly positive integer whose factors are to
                    be found.
        
        Returns:
        Set of ints, representing the complete set of positive factors
        of n.
        """
        p_fact = self.primeFactorisation(n)
        p_lst = list(p_fact.keys())
        iter_lst = [[p ** x for x in range(p_fact[p] + 1)] for p in p_lst]
        res = set()
        for p_pow_tup in itertools.product(*iter_lst):
            res.add(functools.reduce(lambda x, y: x * y, p_pow_tup, 1))
        return res
    
    def factorisationsGenerator(
        self,
        n: int,
        max_factor: Union[int, float]=float("inf"),
        max_n_factors: Union[int, float]=float("inf"),
        proper: bool=False,
    ) -> Generator[Tuple[int], None, None]:
        """
        Generator yielding every factorisation of a strictly positive
        integer into a product of integers greater than 1 subject to given
        constraints.
        
        Args:
            Required positional:
            n (int): The strictly positive integer whose factorisation
                    into integers greater than 1 is to be found.
            
            Optional named:
            max_factor (int/float): If given, gives the largest factor
                    that is allowed in any factorisation yielded.
                Default: float("inf") (i.e. no restriction on the size
                    of any factor in the factorisations yielded)
            max_n_factors (int/float): If given, gives the largest
                    number of factors (including multiplicity) allowed
                    in any factorisation yielded.
                Default: float("inf") (i.e. no restriction on the
                    number of factors in the factorisations yielded)
            proper (bool): Whether the factorisations yielded should
                    all be proper (i.e. whether the trivial factorisation
                    (n,) should be yielded, assuming it satisfies the
                    other constraints).
                Default: True
        
        Yields:
        Tuple of ints giving each of the factorisations of n in turn.
        In each factorisation, the factors comprising the factorisation
        are ordered in increasing size, with repeated factors appearing
        as many times as they are repeated in the factorisation.
        """
        if not max_n_factors: return
        elif max_n_factors == 1:
            if not proper and max_factor >= n:
                yield (n,)
            return
        facts = self.factors(n)
        facts -= {1, n}
        facts = sorted(facts)
        for fact in facts:
            if fact > max_factor: break
            n2 = n // fact
            for facts2 in self.factorisationsGenerator(
                n2,
                max_factor=fact,
                max_n_factors=max_n_factors - 1,
                proper=False
            ):
                yield (*facts2, fact)
        else:
            if max_factor >= n and not proper:
                yield (n,)
        return

    def eulerTotient(self, n: int) -> int:
        """
        Calculates the value of the Euler totient function for
        the strictly positive integer n.

        The Euler totient function value for a strictly positive
        integer n is defined to be the number of strictly positive
        integers no less than n that are coprime with n (i.e. their
        greatest common denominator is 1).

        Args:
            Required positional:
            n (int): Strictly positive integer for which the
                    Euler totient function value is to be
                    calculated.

        Returns:
        Integer (int) giving the value of the Euler totient function
        for n.
        """
        res = 1
        pf = self.primeFactorisation(n)
        for p, f in pf.items():
            res *= p ** (f - 1) * (p - 1)
        return res
    
    def sumOfDivisors(self, n: int) -> int:
        """
        Calculates the value of the sum of divisors function for
        the strictly positive integer n.

        The sum of divisors function value for a strictly positive
        integer n is defined to be the sum of strictly positive
        integers that exactly divide n (including n itself).

        Args:
            Required positional:
            n (int): Strictly positive integer for which the
                    sum of divisors function value is to be
                    calculated.

        Returns:
        Integer (int) giving the value of the sum of divisors function
        for n.
        """
        res = 1
        pf = self.primeFactorisation(n)
        for p, f in pf.items():
            res *= (p ** (f + 1) - 1) // (p - 1)
        return res

class PrimeSPFsieve(SimplePrimeSieve):
    """
    Finds the smallest prime factor for each number and the number of times
    it divides the number and (if use_p_lst) generates a list of primes.
    Methods primeFactors() and primeFactorisation() use this sieve to
    identify unique prime factors and find the factorisation of a given
    positive integer respectively
    """
    def __init__(
        self,
        n_max: Optional[int]=None,
        use_p_lst: bool=True,
        sieve_max: Optional[int]=10 ** 6,
        prime_search_cycle_size_max: int=10 ** 5,
        #extend_mod6: bool=False,
    ):
        #self.extend_mod6 = extend_mod6
        super().__init__(
            n_max=n_max,
            use_p_lst=use_p_lst,
            sieve_max=sieve_max,
            prime_search_cycle_size_max=prime_search_cycle_size_max,
        )
    
    def initialiseSieve(self) -> None:
        self.sieve = [(-1, 0, 1)] * 2
        self.sieve.append((2, 1, 1))
        self.sieve.append((3, 1, 1))
        if self.use_p_lst:
            self.p_lst = [2, 3]

    def _updateCompositeSieveEntry(self, num: int, spf: int, spf_complement: int) -> None:
        if self.sieve[num][0] < spf:
            return
        self.sieve[num] = (spf, self.sieve[spf_complement][1] + 1, self.sieve[spf_complement][2]) if self.sieve[spf_complement][0] == spf else (spf, 1, spf_complement)
        return

    def _initialSieveExtension(self, n_max_end: int) -> int:
        n_max_start = len(self.sieve) - 1
        self.sieve.extend([(x, 1, 1) for x in range(n_max_start + 1, n_max_end + 1)])
    """
    def extendSieve(self, n_max: int) -> None:#, mod6: Optional[bool]=None) -> None:
        #if mod6 is None: mod6 = self.extend_mod6
        if not self.use_p_lst:
            return self.extendSieveNoPLst(n_max)
        #since = time.time()
        n_orig = len(self.sieve) - 1
        if n_orig >= n_max: return
        sieve = self.sieve
        p_lst = self.p_lst
        sieve.extend([(x, 1, 1) for x in range(n_orig + 1, n_max + 1)])
        for p in p_lst:
            if p * p > n_max: break
            for i in range(max(p, (n_orig // p) + 1), (n_max // p) + 1):
                i2 = p * i
                if p > sieve[i2][0]: continue
                sieve[i2] = (p, sieve[i][1] + 1, sieve[i][2]) if sieve[i][0] == p else (p, 1, i)
        
        def incorporatePrime(p: int) -> None:
            #print(f"p = {p}")
            if sieve[p][0] == p: p_lst.append(p)
            else: return
            for i in range(max(p, (n_orig // p) + 1), (n_max // p) + 1):
                i2 = p * i
                if p > sieve[i2][0]: continue
                sieve[i2] = (p, sieve[i][1] + 1, sieve[i][2]) if sieve[i][0] == p else (p, 1, i)
            return
        psc, psc_p_lst, psc_len = self.prime_search_cycle
        mod6 = False
        if mod6:
            # Using the fact that primes greater than 3 are 1 or 5 modulo 6
            start = n_orig + 7 - (n_orig % 6)
            end = isqrt(n_max)
            if n_orig < start - 2 <= end:
                incorporatePrime(start - 2)
            p1 = start - 6
            for p1 in range(start, end - 3, 6):
                incorporatePrime(p1)
                incorporatePrime(p1 + 4)
            p1 += 6
            if p1 == start and max(n_orig, end) < start - 2 <= n_max:
                
                p2 = p1 - 2
                if sieve[p2][0] == p2:
                    p_lst.append(p2)
            if p1 <= end:
                incorporatePrime(p1)
                p2 = p1 + 4
                if sieve[p2][0] == p2:
                    p_lst.append(p2)
                p1 += 6
            #print(p1, n_max - 3)
            for p1 in range(p1, n_max - 3, 6):
                if sieve[p1][0] == p1:
                    p_lst.append(p1)
                p2 = p1 + 4
                if sieve[p2][0] == p2:
                    p_lst.append(p2)
            r = n_max % 6
            #print(r)
            if 1 <= r < 5:
                p = n_max - r + 1
                if p > n_orig and sieve[p][0] == p:
                    p_lst.append(p)
        else:
        
            # Using the fact that primes greater than 2 are 1 modulo 2
            start = n_orig + 1 + (n_orig & 1)
            end = isqrt(n_max)
            #print(start, end)
            p = start - 2
            for p in range(start, end + 1, 2):
                incorporatePrime(p)
                #if sieve[p][0] == p: p_lst.append(p)
                #if p * p > n_max: break
                #if sieve[p][0] != p: continue
                #for i in range(max(p, (n_orig // p) + 1), (n_max // p) + 1):
                #    i2 = p * i
                #    if p > sieve[i2][0]: continue
                #    sieve[i2] = (p, sieve[i][1] + 1, sieve[i][2]) if sieve[i][0] == p else (p, 1, i)
            for p in range(p + 2, n_max + 1, 2):
                #print(p)
                if sieve[p][0] == p: p_lst.append(p)
        #print(f"Time taken = {time.time() - since:.4f} seconds")
        
        return

    def extendSieveNoPLst(self, n_max: int):
        n_orig = len(self.sieve) - 1
        if n_orig >= n_max: return
        sieve = self.sieve
        sieve.extend([(x, 1, 1) for x in range(n_orig + 1, n_max + 1)])
        for i in range(max(2, (n_orig >> 1) + 1), (n_max >> 1) + 1):
            prev_count = sieve[i][1] if sieve[i][0] == 2 else 0
            sieve[i << 1] = (2, prev_count + 1, sieve[i][2]) if sieve[i][0] == 2 else (2, 1, i)
        for p in range(3, n_max + 1, 2):
            if p * p > n_max: break
            if sieve[p][0] != p: continue
            for i in range(max(p, (n_orig // p) + 1), (n_max // p) + 1):
                i2 = p * i
                if p > sieve[i2][0]: continue
                sieve[i2] = (p, sieve[i][1] + 1, sieve[i][2]) if sieve[i][0] == p else (p, 1, i)
        return
    """
    def _isPrimeFromSieve(self, n: int) -> bool:
        return self.sieve[n][0] == n

    def getSmallestPrimeFactor(self, n: int) -> int:
        """
        Gives the smallest prime factor of a strictly positive integer.
        Accomplishes this using the sieve (so will extend the sieve
        to that number if not already covering that number).

        Args:
            Required positional:
            n (int): The strictly positive integer whose smallest
                    prime factor is to be found.
        
        Returns:
        Integer (int) giving the smallest prime factor of n if n
        is greater than 1, otherwise -1 (signifying that the
        number has no prime factors).
        """
        if n <= 1: return -1
        if n > self.sieve_max:
            return super().getSmallestPrimeFactor(n)
        self.extendSieve(n)
        return self.sieve[n][0]

    def primeFactors(self, n: int) -> list[int]:
        """
        Gives the prime factors of a strictly positive integer
        
        Args:
            Required positional:
            n (int): The strictly positive integer of which the prime
                    factors are to be found
        
        Returns:
        List of ints, representing the complete set of prime factors
        of n in strictly increasing order.
        """
        if not isinstance(n, int):
            raise TypeError("n must be an integer")
        if n <= 0:
            raise ValueError("n must be a strictly positive integer")
        #if n > 
        #n_sqrt = isqrt(n)
        if self.isPrime(n):
            return [n]
        self.extendSieve(n)
        res = []
        n2 = n
        if n2 >= len(self.sieve):
            for p in self.primeGenerator(isqrt(n)):
                n3, r = divmod(n2, p)
                if r: continue
                res.append(p)
                n2 = n3
                n3, r = divmod(n2, p)
                while not r:
                    n2 = n3
                    n3, r = divmod(n2, p)
                if n2 < len(self.sieve):
                    break
                elif self.isPrime(n2):
                    res.append(n2)
                    return res
        while n2 != 1:
            res.append(self.sieve[n2][0])
            n2 = self.sieve[n2][2]
        return res

    def primeFactorisation(self, n: int) -> dict[int, int]:
        """
        Gives the prime factorisation of a strictly positive integer.
        Note that by the Fundamental Theorem of Arithmetic this
        factorisation is guaranteed to be unique.
        
        Args:
            Required positional:
            n (int): The strictly positive integer of which the prime
                    factorisation is to be found.
        
        Returns:
        Dictionary (dict) whose keys are the complete set of prime
        factors of n (as ints) and whose values are the corresponding
        power of that prime in the factorisation (also as ints).
        """
        if not isinstance(n, int):
            raise TypeError("n must be an integer")
        if n <= 0:
            raise ValueError("n must be a strictly positive integer")
        if self.isPrime(n):
            return {n: 1}
        self.extendSieve(n)
        res = {}
        n2 = n
        if n2 >= len(self.sieve):
            for p in self.primeGenerator(isqrt(n)):
                n3, r = divmod(n2, p)
                if r: continue
                res[p] = 1
                n2 = n3
                n3, r = divmod(n2, p)
                while not r:
                    n2 = n3
                    n3, r = divmod(n2, p)
                    res[p] += 1
                if n2 < len(self.sieve):
                    break
                elif self.isPrime(n2):
                    break
        if n2 >= len(self.sieve):
            # Note- can only get here if n2 is prime
            res[n2] = 1
            return res
        while n2 != 1:
            res[self.sieve[n2][0]] = self.sieve[n2][1]
            n2 = self.sieve[n2][2]
        return res
