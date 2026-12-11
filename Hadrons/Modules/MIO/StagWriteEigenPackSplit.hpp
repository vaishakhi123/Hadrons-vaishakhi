/*
 * StagWriteEigenPackSplit.hpp, part of Hadrons (https://github.com/aportelli/Hadrons)
 *
 * Copyright (C) 2015 - 2026
 *
 * Hadrons is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 2 of the License, or
 * (at your option) any later version.
 *
 * Hadrons is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with Hadrons.  If not, see <http://www.gnu.org/licenses/>.
 *
 * See the full license in the file "LICENSE" in the top level distribution
 * directory.
 */

/*  END LEGAL */
#ifndef Hadrons_MIO_StagWriteEigenPackSplit_hpp_
#define Hadrons_MIO_StagWriteEigenPackSplit_hpp_

#include <Hadrons/Global.hpp>
#include <Hadrons/Module.hpp>
#include <Hadrons/ModuleFactory.hpp>
#include <Hadrons/EigenPack.hpp>

BEGIN_HADRONS_NAMESPACE

/******************************************************************************
 *  Staggered eigenpack writer with split-grid writing.                       *
 *                                                                            *
 *  Writes the (fine) eigenvectors of an existing eigenpack object, e.g. the  *
 *  output of MSolver::StagLocalCoherenceLanczos*Io32 run with an EMPTY       *
 *  <output> (so that it does not write itself). Files are identical in       *
 *  format and naming to the ordinary multiFile write:                        *
 *      <filestem>.<traj>/v<k>.bin                                            *
 *  so MIO::StagLoadFermionEigenPack(Io32) and ...Split read them unchanged.  *
 *  Use filestem = <Lanczos output> + "_fine" to get the usual names.         *
 *                                                                            *
 *  ioSplit = MPI layout of ONE write group (e.g. "1 1 2 2" = 4 ranks; empty  *
 *  = ordinary write through EigenPackIo::writePack, as a reference).         *
 *  The ranks form P groups. Per batch of P vectors: convert to the I/O       *
 *  precision on the full grid, Grid_split gives group p a whole copy of      *
 *  vector b+p on its split grid, then every group writes its own file at     *
 *  the same time. The fixed per-file cost (open/flush/close, waiting for     *
 *  the slowest rank) overlaps across files instead of adding up. With one    *
 *  group per node, each file is written by a single node (one NFS client).  *
 *                                                                            *
 *  Memory: P full-grid I/O fields (single precision for Io32) + one split    *
 *  field per rank.                                                           *
 *                                                                            *
 *  checkVectors = n > 0 reads n written vectors back the ordinary full-grid  *
 *  way (first and last included) and requires them to equal the in-memory   *
 *  vectors converted to the I/O precision bit for bit (eigenvalue to 1e-14). *
 *  Leave 0 in production.                                                    *
 *                                                                            *
 *  Timers: "convert", "split", "write", "barrier", "check".                 *
 ******************************************************************************/
BEGIN_MODULE_NAMESPACE(MIO)

class StagWriteEigenPackSplitPar: Serializable
{
public:
    GRID_SERIALIZABLE_CLASS_MEMBERS(StagWriteEigenPackSplitPar,
                                    std::string, eigenPack,
                                    std::string, filestem,
                                    unsigned int, size,
                                    std::string, ioSplit,
                                    unsigned int, checkVectors);
};

template <typename FImpl, typename FImplIo>
class TStagWriteEigenPackSplit: public Module<StagWriteEigenPackSplitPar>
{
public:
    typedef typename FImpl::FermionField   Field;
    typedef typename FImplIo::FermionField FieldIo;
    typedef BaseFermionEigenPack<FImpl>    BasePack;
public:
    // constructor
    TStagWriteEigenPackSplit(const std::string name);
    // destructor
    virtual ~TStagWriteEigenPackSplit(void) {};
    // dependency relation
    virtual std::vector<std::string> getInput(void);
    virtual std::vector<std::string> getOutput(void);
    // setup
    virtual void setup(void);
    // execution
    virtual void execute(void);
private:
    unsigned int packSize(BasePack &epack);
    void splitWrite(BasePack &epack, const std::string dir, const Coordinate &layout);
    void checkWrite(BasePack &epack, const std::string dir);
    static std::string vecFilename(const std::string dir, const unsigned int k);
};

MODULE_REGISTER_TMP(StagWriteFermionEigenPackSplit, ARG(TStagWriteEigenPackSplit<STAGIMPL, STAGIMPL>), MIO);
#ifdef GRID_DEFAULT_PRECISION_DOUBLE
MODULE_REGISTER_TMP(StagWriteFermionEigenPackIo32Split, ARG(TStagWriteEigenPackSplit<STAGIMPL, STAGIMPLF>), MIO);
#endif

/******************************************************************************
 *                 TStagWriteEigenPackSplit implementation                    *
 ******************************************************************************/
// constructor /////////////////////////////////////////////////////////////////
template <typename FImpl, typename FImplIo>
TStagWriteEigenPackSplit<FImpl, FImplIo>::TStagWriteEigenPackSplit(const std::string name)
: Module<StagWriteEigenPackSplitPar>(name)
{}

// dependencies/products ///////////////////////////////////////////////////////
template <typename FImpl, typename FImplIo>
std::vector<std::string> TStagWriteEigenPackSplit<FImpl, FImplIo>::getInput(void)
{
    std::vector<std::string> in = {par().eigenPack};

    return in;
}

template <typename FImpl, typename FImplIo>
std::vector<std::string> TStagWriteEigenPackSplit<FImpl, FImplIo>::getOutput(void)
{
    std::vector<std::string> out;

    return out;
}

// setup ///////////////////////////////////////////////////////////////////////
template <typename FImpl, typename FImplIo>
void TStagWriteEigenPackSplit<FImpl, FImplIo>::setup(void)
{
    if (par().filestem.find("shuffle") != std::string::npos)
    {
        // Grid's Lime writer then records a zero payload length (RIKER notes #21)
        HADRONS_ERROR(Argument, "filestem '" + par().filestem + "' contains \"shuffle\": "
                      "the files would get a zero-length binary record header");
    }
}

// number of vectors to write //////////////////////////////////////////////////
template <typename FImpl, typename FImplIo>
unsigned int TStagWriteEigenPackSplit<FImpl, FImplIo>::packSize(BasePack &epack)
{
    unsigned int n = static_cast<unsigned int>(std::min(epack.evec.size(), epack.eval.size()));

    if ((par().size > 0) and (par().size < n))
    {
        n = par().size;
    }
    else if (par().size > n)
    {
        HADRONS_ERROR(Size, "size " + std::to_string(par().size) + " > "
                      + std::to_string(n) + " vectors in eigenpack '" + par().eigenPack + "'");
    }

    return n;
}

// file of eigenvector k (as EigenPackIo::writePack, multiFile) ///////////////
template <typename FImpl, typename FImplIo>
std::string TStagWriteEigenPackSplit<FImpl, FImplIo>::vecFilename(const std::string dir,
                                                                  const unsigned int k)
{
    return dir + "/v" + std::to_string(k) + ".bin";
}

// split-grid write ////////////////////////////////////////////////////////////
template <typename FImpl, typename FImplIo>
void TStagWriteEigenPackSplit<FImpl, FImplIo>::splitWrite(BasePack &epack,
                                                          const std::string dir,
                                                          const Coordinate &layout)
{
    const unsigned int size   = packSize(epack);
    GridBase           *rbIo  = getGrid<FieldIo>(true, 1);
    GridCartesian      *full  = dynamic_cast<GridCartesian *>(getGrid<FieldIo>(false, 1));

    if (full == nullptr)
    {
        HADRONS_ERROR(Definition, "full I/O grid is not a GridCartesian");
    }
    if (epack.evec[0].Grid()->_ndimension != full->_ndimension)
    {
        HADRONS_ERROR(Implementation, "ioSplit is implemented for 4d (Ls = 1) eigenvectors only");
    }
    if (static_cast<int>(layout.size()) != static_cast<int>(full->_ndimension))
    {
        HADRONS_ERROR(Size, "ioSplit '" + par().ioSplit + "' has "
                      + std::to_string(layout.size()) + " entries, the grid has "
                      + std::to_string(full->_ndimension) + " dimensions");
    }
    for (int d = 0; d < static_cast<int>(full->_ndimension); ++d)
    {
        if ((layout[d] <= 0) or (full->ProcessorGrid()[d] % layout[d] != 0))
        {
            HADRONS_ERROR(Size, "ioSplit '" + par().ioSplit
                          + "' does not divide the MPI layout in dimension "
                          + std::to_string(d));
        }
    }

    GridCartesian         splitFull(full->FullDimensions(), full->_simd_layout, layout, *full);
    GridRedBlackCartesian splitRb(&splitFull);

    const unsigned int   nPart = full->ProcessorCount()/splitFull.ProcessorCount();
    const unsigned int   part  = GridSplitVectorIndex(full, &splitFull);
    const int            cb    = epack.evec[0].Checkerboard();
    std::vector<double>  t(size, 0.);
    FieldIo              split(&splitRb);
    std::vector<FieldIo> batch(nPart, rbIo);
    ScidacWriter         writer(splitRb.IsBoss());

    LOG(Message) << "Split write of " << size << " eigenvectors to '" << dir
                 << "': " << nPart << " partitions of layout " << layout
                 << " (MPI layout " << full->ProcessorGrid() << ")" << std::endl;
    makeFileDir(vecFilename(dir, 0), full);
    full->Barrier();
    for (auto &f: batch)
    {
        f.Checkerboard() = cb;
    }
    for (unsigned int b = 0; b < size; b += nPart)
    {
        const unsigned int k = b + part;

        startTimer("convert");
        for (unsigned int p = 0; p < nPart; ++p)
        {
            if (b + p < size)
            {
                if (epack.evec[b + p].Checkerboard() != cb)
                {
                    HADRONS_ERROR(Definition, "eigenvector " + std::to_string(b + p)
                                  + " has a different checkerboard from vector 0");
                }
                if constexpr (std::is_same<Field, FieldIo>::value)
                {
                    batch[p] = epack.evec[b + p];
                }
                else
                {
                    precisionChange(batch[p], epack.evec[b + p]);
                }
            }
            else
            {
                batch[p] = Zero();
            }
            batch[p].Checkerboard() = cb;
        }
        stopTimer("convert");
        startTimer("split");
        Grid_split(batch, split);
        stopTimer("split");
        startTimer("write");
        if (k < size)
        {
            VecRecord vecRecord;
            double    dt = -usecond();

            vecRecord.eval  = epack.eval[k];
            vecRecord.index = k;
            writer.open(vecFilename(dir, k));
            EigenPackIo::writeHeader(writer, epack.record);
            writer.writeScidacFieldRecord(split, vecRecord, DEFAULT_ASCII_PREC);
            writer.close();
            dt += usecond();
            if (splitFull.IsBoss())
            {
                t[k] = dt*1.0e-6;
            }
        }
        stopTimer("write");
        startTimer("barrier");
        full->Barrier();
        stopTimer("barrier");
    }
    full->GlobalSumVector(t.data(), size);

    // per-batch slowest/fastest file write (seconds), as seen by each partition's boss
    double tSlowSum = 0.;
    for (unsigned int b = 0; b < size; b += nPart)
    {
        unsigned int n    = std::min(nPart, size - b);
        double       tMax = 0., tMin = 1.0e30;

        for (unsigned int p = 0; p < n; ++p)
        {
            tMax = std::max(tMax, t[b + p]);
            tMin = std::min(tMin, t[b + p]);
        }
        tSlowSum += tMax;
        if ((b/nPart) % 50 == 0)
        {
            LOG(Message) << "Split write batch " << b/nPart << " (vectors " << b << "-"
                         << b + n - 1 << "): slowest " << tMax << " s, fastest "
                         << tMin << " s" << std::endl;
        }
    }
    LOG(Message) << "Split write: sum of slowest file writes " << tSlowSum << " s over "
                 << (size + nPart - 1)/nPart << " batches" << std::endl;
}

// read some written vectors back the ordinary way and compare /////////////////
template <typename FImpl, typename FImplIo>
void TStagWriteEigenPackSplit<FImpl, FImplIo>::checkWrite(BasePack &epack,
                                                          const std::string dir)
{
    const unsigned int size = packSize(epack);
    const unsigned int n    = std::min(par().checkVectors, size);
    GridBase           *rbIo = getGrid<FieldIo>(true, 1);
    FieldIo            io(rbIo), ref(rbIo), diff(rbIo);
    ScidacReader       reader;
    PackRecord         record;
    bool               fail = false;

    for (unsigned int i = 0; i < n; ++i)
    {
        unsigned int k   = (n == 1) ? 0 : (i*(size - 1))/(n - 1);
        RealD        evk = 0.;

        reader.open(vecFilename(dir, k));
        EigenPackIo::readHeader(record, reader);
        EigenPackIo::readElement<FieldIo>(io, evk, k, reader);
        reader.close();
        if constexpr (std::is_same<Field, FieldIo>::value)
        {
            ref = epack.evec[k];
        }
        else
        {
            precisionChange(ref, epack.evec[k]);
        }
        io.Checkerboard() = ref.Checkerboard();
        diff              = io - ref;
        RealD nr = norm2(ref), nd = norm2(diff);
        RealD de = std::abs(evk - epack.eval[k]);
        LOG(Message) << "Split write check: vector " << k << " |v|^2 = " << nr
                     << " |file - memory|^2 = " << nd << " eval file " << evk
                     << " memory " << epack.eval[k] << std::endl;
        if ((nd != 0.) or (de > 1.0e-14*std::abs(epack.eval[k])))
        {
            fail = true;
        }
    }
    if (fail)
    {
        HADRONS_ERROR(Io, "split-written files differ from the eigenvectors in memory");
    }
    LOG(Message) << "Split write check: " << n << " files read back identical to memory"
                 << std::endl;
}

// execution ///////////////////////////////////////////////////////////////////
template <typename FImpl, typename FImplIo>
void TStagWriteEigenPackSplit<FImpl, FImplIo>::execute(void)
{
    auto               &epack = envGet(BasePack, par().eigenPack);
    const unsigned int size   = packSize(epack);
    int                traj   = vm().getTrajectory();
    std::string        dir    = par().filestem + ((traj < 0) ? "" : ("." + std::to_string(traj)));

    if (size == 0)
    {
        HADRONS_ERROR(Size, "eigenpack '" + par().eigenPack + "' is empty");
    }
    if (par().ioSplit.empty())
    {
        LOG(Message) << "Ordinary write of " << size << " eigenvectors to '" << dir
                     << "'" << std::endl;
        startTimer("ordinary write");
        if constexpr (std::is_same<Field, FieldIo>::value)
        {
            EigenPackIo::writePack<Field, FieldIo>(dir, epack.evec, epack.eval, epack.record,
                                                   0, size, true);
        }
        else
        {
            EigenPackIo::writePack<Field, FieldIo>(dir, epack.evec, epack.eval, epack.record,
                                                   0, size, true, getGrid<FieldIo>(true, 1));
        }
        stopTimer("ordinary write");
    }
    else
    {
        startTimer("split write");
        splitWrite(epack, dir, strToVec<int>(par().ioSplit));
        stopTimer("split write");
    }
    if (par().checkVectors > 0)
    {
        startTimer("check");
        checkWrite(epack, dir);
        stopTimer("check");
    }
}

END_MODULE_NAMESPACE

END_HADRONS_NAMESPACE

#endif // Hadrons_MIO_StagWriteEigenPackSplit_hpp_
