# use this as a wrapper to dispatch ldiv! to upper and lower solves - maintaining efficiency compared to ldiv!(::LU,AbstractVecOrMat{<:Dual}) which also disptches to upper and lower solves. In the case of a Matrix we perform solves on transpose(vec)
struct SolveMat{M,V<:AbstractMatrix}
    vec::V
end
SolveMat{M}(vec::V) where {M,V<:AbstractMatrix} = SolveMat{M,V}(vec)
parent(S::SolveMat) = S.vec

function _check_self_solve(A::LU, B::SolveMat{M,V}) where {M,V}
    n = checksquare(A.factors)
    P = parent(B)
    nb = size(P,2)
    nb == n || throw(DimensionMismatch(
        lazy"second dimension of left hand side A, $n, and first dimension of right hand side B, $nb, must be equal"))
    return nothing
end

# same solve path as ldiv!(::LU, ::AbstractVector), but we consider speciailzed logic for transposed matrices, maintaining cache locality
function ldiv!(A::LU,B::SolveMat)
    _check_self_solve(A,B)
    _apply_ipiv_cols!(A, parent(B))
    ldiv!(UpperTriangular(A.factors), ldiv!(UnitLowerTriangular(A.factors), B))
end

# ---------------------------------------------------------------------------
# U \ B
# ---------------------------------------------------------------------------
function ldiv!(A::UpperTriangular, B::SolveMat{M}) where {M}
    F = parent(A)
    n = size(F,1)
    P = parent(B)                 # M × n, columns contiguous
    @inbounds for j in n:-1:1
        ajj = F[j, j]
        iszero(ajj) && throw(SingularException(j))
        @simd ivdep for k in 1:M
            P[k, j] = ajj \ P[k, j]
        end
        for i in 1:j-1
            a = F[i, j]
            @simd ivdep for k in 1:M
                P[k, i] -= a * P[k, j]
            end
        end
    end
    return B
end

# ---------------------------------------------------------------------------
# L \ B  (unit diagonal)
# ---------------------------------------------------------------------------
function ldiv!(A::UnitLowerTriangular, B::SolveMat{M}) where {M}
    F = parent(A)
    n = size(F,1)
    P = parent(B)
    @inbounds for j in 1:n
        for i in j+1:n
            a = F[i, j]
            @simd ivdep for k in 1:M
                P[k, i] -= a * P[k, j]
            end
        end
    end
    return B
end

# ---------------------------------------------------------------------------
# Quick check against the stock kernel (run manually)
# ---------------------------------------------------------------------------
# for M in (1, 3, 8, 13, 40), n in (1, 5, 50)
#     F  = lu(rand(n, n) + n*I)
#     P  = rand(M, n)
#     B1 = SelfTranspose{M}(copy(P))
#     B2 = Matrix(transpose(P))                 # n × M, plain matrix
#     ldiv!(UpperTriangular(F.factors), ldiv!(UnitLowerTriangular(F.factors), B1))
#     ldiv!(UpperTriangular(F.factors), ldiv!(UnitLowerTriangular(F.factors), B2))
#     @assert B1.mat ≈ B2
# end
