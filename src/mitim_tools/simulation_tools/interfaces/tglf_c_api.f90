!---------------------------------------------------------------------------
! tglf_c_api.f90
!
! PURPOSE:
!   Thin Fortran wrapper exposing TGLF subroutines and output variables
!   through C-compatible interfaces (iso_c_binding).  This file lives in
!   MITIM-fusion and is compiled together with the TGLF non-MPI sources
!   to produce libtglf_serial.so, loaded by tglf_inprocess.py via ctypes.
!
! NOTES:
!   * All real quantities come from tglf_interface which is compiled with
!     -fdefault-real-8, making Fortran REAL == 8 bytes == c_double.
!   * Arrays are sized to nsm-1 = 11 (maximum ion species count).
!   * tglf_error() calls STOP on fatal errors — only valid inputs should be
!     passed from MITIM's workflow.
!---------------------------------------------------------------------------

module tglf_c_api

  use iso_c_binding
  use tglf_interface, only: &
    tglf_path_in,           &
    tglf_quiet_flag_in,     &
    tglf_dump_flag_in,      &
    tglf_ns_in,             &
    tglf_elec_pflux_out,    &
    tglf_elec_eflux_out,    &
    tglf_elec_eflux_low_out,&
    tglf_elec_mflux_out,    &
    tglf_elec_expwd_out,    &
    tglf_ion_pflux_out,     &
    tglf_ion_eflux_out,     &
    tglf_ion_eflux_low_out, &
    tglf_ion_mflux_out,     &
    tglf_ion_expwd_out

  implicit none

contains

  ! -------------------------------------------------------------------------
  ! c_tglf_set_path
  !   Set tglf_path_in (null-terminated C string) and disable verbose output.
  ! -------------------------------------------------------------------------
  subroutine c_tglf_set_path(path_cstr) bind(C, name="c_tglf_set_path")
    character(kind=c_char), dimension(*), intent(in) :: path_cstr
    integer :: i

    tglf_path_in = ' '
    do i = 1, 256
      if (path_cstr(i) == c_null_char) exit
      tglf_path_in(i:i) = path_cstr(i)
    end do
    tglf_quiet_flag_in = .true.
    tglf_dump_flag_in  = .false.

  end subroutine c_tglf_set_path

  ! -------------------------------------------------------------------------
  ! c_tglf_read_input
  !   Read parameters from input.tglf.gen located in the path set by
  !   c_tglf_set_path.  Fortran reads: trim(tglf_path_in)//'input.tglf.gen'
  ! -------------------------------------------------------------------------
  subroutine c_tglf_read_input() bind(C, name="c_tglf_read_input")
    call tglf_read_input()
  end subroutine c_tglf_read_input

  ! -------------------------------------------------------------------------
  ! c_tglf_run
  !   Execute TGLF transport model (serial path; no file writes).
  ! -------------------------------------------------------------------------
  subroutine c_tglf_run() bind(C, name="c_tglf_run")
    call tglf_run()
  end subroutine c_tglf_run

  ! -------------------------------------------------------------------------
  ! c_tglf_get_outputs
  !   Copy output module variables into C-accessible arguments.
  !   ion arrays have length 11 (nsm-1 where nsm=12).
  ! -------------------------------------------------------------------------
  subroutine c_tglf_get_outputs(              &
       ns_out,                                &
       elec_pflux, elec_eflux, elec_eflux_low,&
       elec_mflux, elec_expwd,                &
       ion_pflux, ion_eflux, ion_eflux_low,   &
       ion_mflux,  ion_expwd                  &
       ) bind(C, name="c_tglf_get_outputs")

    integer(c_int), intent(out) :: ns_out
    real(c_double), intent(out) :: elec_pflux
    real(c_double), intent(out) :: elec_eflux
    real(c_double), intent(out) :: elec_eflux_low
    real(c_double), intent(out) :: elec_mflux
    real(c_double), intent(out) :: elec_expwd
    real(c_double), intent(out) :: ion_pflux(11)
    real(c_double), intent(out) :: ion_eflux(11)
    real(c_double), intent(out) :: ion_eflux_low(11)
    real(c_double), intent(out) :: ion_mflux(11)
    real(c_double), intent(out) :: ion_expwd(11)

    ns_out          = tglf_ns_in
    elec_pflux      = tglf_elec_pflux_out
    elec_eflux      = tglf_elec_eflux_out
    elec_eflux_low  = tglf_elec_eflux_low_out
    elec_mflux      = tglf_elec_mflux_out
    elec_expwd      = tglf_elec_expwd_out
    ion_pflux       = tglf_ion_pflux_out
    ion_eflux       = tglf_ion_eflux_out
    ion_eflux_low   = tglf_ion_eflux_low_out
    ion_mflux       = tglf_ion_mflux_out
    ion_expwd       = tglf_ion_expwd_out

  end subroutine c_tglf_get_outputs

  ! -------------------------------------------------------------------------
  ! c_tglf_get_spectrum
  !   Copy the ky spectrum of the last c_tglf_run into C-accessible arrays:
  !
  !   nky_out, nmodes_out    number of ky values and of modes
  !   nfields_out            field slots in sum_flux (1 phi, 2 +A_par,
  !                          3 +B_par), as in out.tglf.sum_flux_spectrum
  !   fields_mask_out        1 (phi) + 2 if A_par (use_bper) + 4 if B_par (use_bpar)
  !   nspec_out              species in sum_flux (ns - ns0 + 1)
  !   ky(i)                  ky_spectrum, i = 1..nky
  !   eigenvalue(k,n,i)      k = 1 growth rate, 2 frequency; mode n, ky i
  !                          (eigenvalue_spectrum_out, as out.tglf.eigenvalue_spectrum)
  !   sum_flux(q,is,j,i)     q = particle flux, energy flux, toroidal stress,
  !                          parallel stress, exchange; species is (1 = ns0),
  !                          field j, ky i: the dky-weighted, mode-summed flux,
  !                          computed exactly as write_tglf_sum_flux_spectrum
  !                          (tglf_inout.f90) computes out.tglf.sum_flux_spectrum,
  !                          so the sum over i is the total flux
  !
  !   Only the leading (nky, nmodes, nspec, nfields) part of each array is
  !   set; the rest is zero.  nky_out = 0 if no TGLF_TM spectrum exists
  !   (e.g. the neural-network path), as the file writer then reports.
  ! -------------------------------------------------------------------------
  subroutine c_tglf_get_spectrum(            &
       nky_out, nmodes_out, nfields_out,     &
       fields_mask_out, nspec_out,           &
       ky, eigenvalue, sum_flux              &
       ) bind(C, name="c_tglf_get_spectrum")

    use tglf_dimensions, only: nkym, nsm, maxmodes, ns0, ns, nky
    use tglf_global,     only: new_start, use_bper_in, use_bpar_in,   &
                               nmodes_in, kygrid_model_in,            &
                               flux_spectrum_out, eigenvalue_spectrum_out
    use tglf_kyspectrum, only: ky_spectrum, dky_spectrum

    integer(c_int), intent(out) :: nky_out, nmodes_out, nfields_out, nspec_out
    integer(c_int), intent(out) :: fields_mask_out
    real(c_double), intent(out) :: ky(nkym)
    real(c_double), intent(out) :: eigenvalue(2, maxmodes, nkym)
    real(c_double), intent(out) :: sum_flux(5, nsm, 3, nkym)

    integer :: i, j, is, imax, jmax, q
    real :: dky, dky0, dky1, ky0, ky1
    real :: f0(5), f1(5)

    ky         = 0.0
    eigenvalue = 0.0
    sum_flux   = 0.0
    nky_out     = 0
    nmodes_out  = 0
    nfields_out = 0
    nspec_out   = 0
    fields_mask_out = 0
    if (new_start) return

    jmax = 1
    if (use_bper_in) jmax = 2
    if (use_bpar_in) jmax = 3

    nky_out     = nky
    nmodes_out  = nmodes_in
    nfields_out = jmax
    nspec_out   = ns - ns0 + 1
    fields_mask_out = 1
    if (use_bper_in) fields_mask_out = fields_mask_out + 2
    if (use_bpar_in) fields_mask_out = fields_mask_out + 4

    do i = 1, nky
      ky(i) = ky_spectrum(i)
      do imax = 1, nmodes_in
        eigenvalue(1, imax, i) = eigenvalue_spectrum_out(1, i, imax)
        eigenvalue(2, imax, i) = eigenvalue_spectrum_out(2, i, imax)
      end do
    end do

    ! Same loop and weights as write_tglf_sum_flux_spectrum
    do is = ns0, ns
      do j = 1, jmax
        f0   = 0.0
        dky0 = 0.0
        ky0  = 0.0
        dky1 = 0.0
        do i = 1, nky
          ky1 = ky_spectrum(i)
          dky = dky_spectrum(i)
          if (i == 1) then
            dky1 = ky1
          else if (kygrid_model_in /= 0) then
            dky  = log(ky1/ky0)/(ky1 - ky0)
            dky1 = ky1*(1.0 - ky0*dky)
            dky0 = ky0*(ky1*dky - 1.0)
          end if
          f1 = 0.0
          do imax = 1, nmodes_in
            do q = 1, 5
              f1(q) = f1(q) + flux_spectrum_out(q, is, j, i, imax)
            end do
          end do
          do q = 1, 5
            sum_flux(q, is - ns0 + 1, j, i) = dky0*f0(q) + dky1*f1(q)
          end do
          f0  = f1
          ky0 = ky1
        end do
      end do
    end do

  end subroutine c_tglf_get_spectrum

end module tglf_c_api
